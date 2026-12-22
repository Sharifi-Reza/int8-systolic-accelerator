`default_nettype none

// The accelerator: Y = X * W for INT8 matrices of any size that fits the buffers.
//
// How the host uses it:
//   1. write X and W into the input and weight buffers, padded with zeros to
//      multiples of N
//   2. set cfg_*, raise start for one cycle, wait for done
//   3. read the INT32 sums and the counters
//
// Buffer rows hold N values, value 0 in the lowest bits:
//   input   row kt*M + m              x[m][kt*N + 0 .. N-1]
//   weight  row (jt*KT + kt)*N + i    W[kt*N + i][jt*N + 0 .. N-1]
//   output  row jt*M + m              y[m][jt*N + 0 .. N-1]
// where KT = ceil(K/N), kt = 0 .. KT-1 and jt = 0 .. ceil(J/N)-1.
//
// The host may write the input and weight buffers at any time, but must leave
// alone the rows a running layer uses. It can read the output buffer only while
// busy is low.
module accel_top #(
    parameter N          = 8,
    parameter DW         = 8,
    parameter PSW        = 2*DW + $clog2(N),
    parameter AW         = 32,
    parameter SIZE_W     = 16,
    parameter I_AW       = 12,  // 2^I_AW rows in the input buffer
    parameter W_AW       = 11,
    parameter O_AW       = 10,
    parameter DOUBLE_BUF = 1
) (
    input  wire              clk,
    input  wire              rst,

    // host: buffers
    input  wire              host_i_we,
    input  wire [I_AW-1:0]   host_i_addr,
    input  wire [N*DW-1:0]   host_i_data,
    input  wire              host_w_we,
    input  wire [W_AW-1:0]   host_w_addr,
    input  wire [N*DW-1:0]   host_w_data,
    input  wire              host_o_re,
    input  wire [O_AW-1:0]   host_o_addr,
    output wire [N*AW-1:0]   host_o_data,    // one cycle after host_o_re

    // host: control
    input  wire              start,
    input  wire [SIZE_W-1:0] cfg_m,          // M
    input  wire [SIZE_W-1:0] cfg_kt,         // ceil(K/N)
    input  wire [SIZE_W-1:0] cfg_jt,         // ceil(J/N)
    output wire              busy,
    output wire              done,

    // counters; host accesses are not counted
    output wire [31:0]       cnt_cycles,
    output wire [31:0]       cnt_w_reads,
    output wire [31:0]       cnt_i_reads,
    output wire [31:0]       cnt_o_reads,
    output wire [31:0]       cnt_o_writes
);
    wire             w_re, i_re, o_re, o_we, o_acc;
    wire [W_AW-1:0]  w_raddr;
    wire [I_AW-1:0]  i_raddr;
    wire [O_AW-1:0]  o_raddr, o_waddr;
    wire             load_w, valid_in, swap_in, sum_valid;
    wire [N*DW-1:0]  w_row, x_row;
    wire [N*PSW-1:0] sum_row;
    wire [N*AW-1:0]  o_rdata;      // old row
    reg  [N*AW-1:0]  o_wdata;      // new row

    controller #(
        .N(N), .SIZE_W(SIZE_W), .I_AW(I_AW), .W_AW(W_AW), .O_AW(O_AW), .DOUBLE_BUF(DOUBLE_BUF)
    ) u_ctrl (
        .clk(clk), .rst(rst),
        .start(start), .cfg_m(cfg_m), .cfg_kt(cfg_kt), .cfg_jt(cfg_jt),
        .busy(busy), .done(done),
        .w_re(w_re), .w_raddr(w_raddr), .i_re(i_re), .i_raddr(i_raddr),
        .load_w(load_w), .valid_in(valid_in), .swap_in(swap_in),
        .sum_valid(sum_valid),
        .o_re(o_re), .o_raddr(o_raddr), .o_we(o_we), .o_waddr(o_waddr), .o_acc(o_acc),
        .cnt_cycles(cnt_cycles), .cnt_w_reads(cnt_w_reads), .cnt_i_reads(cnt_i_reads),
        .cnt_o_reads(cnt_o_reads), .cnt_o_writes(cnt_o_writes)
    );

    buffer_1r1w #(.W(N*DW), .AW(I_AW)) u_ibuf (
        .clk(clk),
        .we(host_i_we), .waddr(host_i_addr), .wdata(host_i_data),
        .re(i_re), .raddr(i_raddr), .rdata(x_row)
    );

    buffer_1r1w #(.W(N*DW), .AW(W_AW)) u_wbuf (
        .clk(clk),
        .we(host_w_we), .waddr(host_w_addr), .wdata(host_w_data),
        .re(w_re), .raddr(w_raddr), .rdata(w_row)
    );

    // en stays high: when there is nothing to send, valid_in is low instead.
    systolic_core #(.N(N), .DW(DW), .PSW(PSW)) u_core (
        .clk(clk), .rst(rst), .en(1'b1),
        .load_w(load_w), .w_in(w_row),
        .valid_in(valid_in), .swap_in(swap_in), .x_in(x_row),
        .valid_out(sum_valid), .sum_out(sum_row)
    );

    // The host shares the read port and gets it when no layer is running.
    buffer_1r1w #(.W(N*AW), .AW(O_AW)) u_obuf (
        .clk(clk),
        .we(o_we), .waddr(o_waddr), .wdata(o_wdata),
        .re(busy ? o_re : host_o_re), .raddr(busy ? o_raddr : host_o_addr), .rdata(o_rdata)
    );
    assign host_o_data = o_rdata;

    // ---------------------------------------------------------------- accumulate
    // Cycle c:   sums leave the array, and the old row is read.
    // Cycle c+1: old row + sums (or the sums alone) are written back.
    reg  [N*PSW-1:0] sum_q;
    wire [N*AW-1:0]  old_row;

    always @(posedge clk) begin
        if (rst)
            sum_q <= {(N*PSW){1'b0}};
        else
            sum_q <= sum_row;
    end

    integer c;
    always @* begin
        for (c = 0; c < N; c = c + 1)
            o_wdata[c*AW +: AW] =
                (o_acc ? old_row[c*AW +: AW] : {AW{1'b0}}) +
                {{(AW-PSW){sum_q[c*PSW + PSW-1]}}, sum_q[c*PSW +: PSW]};
    end

    // At N = 1 and M = 1 every tile adds to the same row in consecutive cycles, so
    // a row is read in the cycle in which its new value is still being written.
    // The read returns the old value, and the new one is taken from here instead.
    // Consecutive tiles are at least 3N - 2 >= 4 cycles apart for N >= 2, so larger
    // arrays do not need this.
    generate
        if (N == 1) begin : g_forward
            reg             hit;
            reg [N*AW-1:0]  data;
            always @(posedge clk) begin
                if (rst) begin
                    hit  <= 1'b0;
                    data <= {(N*AW){1'b0}};
                end else begin
                    hit  <= o_we && o_re && (o_waddr == o_raddr);
                    data <= o_wdata;
                end
            end
            assign old_row = hit ? data : o_rdata;
        end else begin : g_plain
            assign old_row = o_rdata;
        end
    endgenerate
endmodule

`default_nettype wire
