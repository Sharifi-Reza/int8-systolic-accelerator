`default_nettype none

// Sequences one layer: all K-tiles of the first group of N output columns, then
// the next group. It makes the buffer addresses, the control signals of
// systolic_core and the counters. It never touches the data.
//
//   IDLE -> LOAD_FIRST -> STREAM (once per tile) -> DRAIN -> DONE
//
// Schedule of one tile. t counts from the read of the tile's first vector:
//   t = 0 .. M-1               read the M input vectors
//   t = pre_at .. pre_at+N-1   read the next tile's weights, bottom row first
//   t = max(M, pre_at + N)     becomes t = 0 of the next tile
//
//   double buffering on:   pre_at = 2N - 2       the swap flag has just reached PE(N-1,N-1)
//   double buffering off:  pre_at = M + 2N - 2   the last vector has left PE(N-1,N-1)
//
// The input and weight buffers both answer one cycle after the read. Everything
// reaches the array one cycle later than t, so the distances above are also the
// distances the array sees.
//
// When M is too short to hide the preload, the array keeps running and gets
// invalid cycles (valid_in = 0). Stopping it would also stop the swap flag, and
// the preload would then overwrite weights still in use.
module controller #(
    parameter N          = 8,
    parameter SIZE_W     = 16,  // width of the size inputs; 3N must fit in SIZE_W bits
    parameter I_AW       = 12,  // address widths of the three buffers
    parameter W_AW       = 11,
    parameter O_AW       = 10,
    parameter DOUBLE_BUF = 1    // 0: load a tile's weights only after the previous tile is finished
) (
    input  wire              clk,
    input  wire              rst,

    input  wire              start,     // taken when not busy
    input  wire [SIZE_W-1:0] cfg_m,     // input vectors, M
    input  wire [SIZE_W-1:0] cfg_kt,    // tiles along K, ceil(K/N)
    input  wire [SIZE_W-1:0] cfg_jt,    // tiles along J, ceil(J/N)
    output wire              busy,
    output wire              done,      // stays high until the next start

    // buffer reads
    output wire              w_re,
    output reg  [W_AW-1:0]   w_raddr,
    output wire              i_re,
    output reg  [I_AW-1:0]   i_raddr,

    // to systolic_core, in the cycle in which the buffers answer
    output reg               load_w,
    output reg               valid_in,
    output reg               swap_in,

    // accumulation: read the old row when sums arrive, write the new one a cycle later
    input  wire              sum_valid,
    output wire              o_re,
    output reg  [O_AW-1:0]   o_raddr,
    output reg               o_we,
    output reg  [O_AW-1:0]   o_waddr,
    output reg               o_acc,     // 1: add to the old row, 0: overwrite it

    // counters of the current or last layer
    output reg  [31:0]       cnt_cycles,
    output reg  [31:0]       cnt_w_reads,
    output reg  [31:0]       cnt_i_reads,
    output reg  [31:0]       cnt_o_reads,
    output reg  [31:0]       cnt_o_writes
);
    localparam [2:0] S_IDLE       = 3'd0,
                     S_LOAD_FIRST = 3'd1,
                     S_STREAM     = 3'd2,
                     S_DRAIN      = 3'd3,
                     S_DONE       = 3'd4;

    // Two extra bits, so that t can hold M + 3N.
    localparam TW = SIZE_W + 2;

    // Constants with the width of the values they are used with.
    /* verilator lint_off WIDTHTRUNC */
    localparam [TW-1:0]   T_ROWS   = N;
    localparam [TW-1:0]   T_TRAVEL = 2*N - 2;    // PE(0,0) to PE(N-1,N-1)
    localparam [W_AW-1:0] W_FIRST  = N - 1;      // bottom row of tile 0
    localparam [W_AW-1:0] W_JUMP   = 2*N - 1;    // top row of a tile to bottom row of the next
    /* verilator lint_on WIDTHTRUNC */
    localparam [SIZE_W-1:0] ONE  = 1;
    localparam [TW-1:0]     TONE = 1;

    reg [2:0]        state;
    reg [SIZE_W-1:0] m, kt, jt;      // sizes of the running layer
    reg [TW-1:0]     t;              // position in the tile, or in the first load
    reg [SIZE_W-1:0] k, j;           // tile being streamed

    assign busy = (state != S_IDLE) && (state != S_DONE);
    assign done = (state == S_DONE);

    wire go         = start && !busy;
    wire size_zero  = (cfg_m == 0) || (cfg_kt == 0) || (cfg_jt == 0);

    // ---------------------------------------------------------------- schedule
    wire [TW-1:0] m_t      = {2'b00, m};
    wire [TW-1:0] pre_at   = (DOUBLE_BUF != 0) ? T_TRAVEL : m_t + T_TRAVEL;
    wire [TW-1:0] pre_end  = pre_at + T_ROWS;
    wire [TW-1:0] tile_len = (m_t > pre_end) ? m_t : pre_end;

    wire k_last    = (k == kt - ONE);
    wire tile_last = k_last && (j == jt - ONE);

    wire first_load = (state == S_LOAD_FIRST);
    // At N = 1 pre_at is 0 and the first comparison is always true, hence the lint switch.
    /* verilator lint_off UNSIGNED */
    wire preload    = (state == S_STREAM) && !tile_last && (t >= pre_at) && (t < pre_end);
    /* verilator lint_on UNSIGNED */

    assign w_re = first_load || preload;
    assign i_re = (state == S_STREAM) && (t < m_t);

    // Row of the weight tile being read: high on its last (top) row.
    wire w_top = first_load ? (t == T_ROWS - TONE) : (t == pre_end - TONE);

    // ---------------------------------------------------------------- output side
    // Sums arrive in the order the vectors were sent, so counting them is enough
    // to know which row and which tile they belong to.
    reg [SIZE_W-1:0] o_m, o_k, o_j;
    reg [O_AW-1:0]   o_base;         // first row of the current group of columns
    reg              o_we_last;      // this write is the last one of the layer

    wire o_m_last = (o_m == m - ONE);
    wire o_k_last = (o_k == kt - ONE);

    // The first K-tile overwrites, so it has nothing to read.
    assign o_re = sum_valid && (o_k != 0);

    // ---------------------------------------------------------------- FSM
    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE;
            m     <= 0;
            kt    <= 0;
            jt    <= 0;
            t     <= 0;
            k     <= 0;
            j     <= 0;
        end else begin
            case (state)
                S_IDLE, S_DONE:
                    if (start) begin
                        state <= size_zero ? S_DONE : S_LOAD_FIRST;
                        m     <= cfg_m;
                        kt    <= cfg_kt;
                        jt    <= cfg_jt;
                        t     <= 0;
                        k     <= 0;
                        j     <= 0;
                    end

                S_LOAD_FIRST:
                    if (w_top) begin
                        state <= S_STREAM;
                        t     <= 0;
                    end else
                        t <= t + TONE;

                S_STREAM:
                    if (tile_last && t == m_t - TONE) begin
                        state <= S_DRAIN;
                        t     <= 0;
                    end else if (t == tile_len - TONE) begin
                        t <= 0;
                        k <= k_last ? 0 : k + ONE;
                        if (k_last)
                            j <= j + ONE;
                    end else
                        t <= t + TONE;

                S_DRAIN:
                    if (o_we && o_we_last)
                        state <= S_DONE;

                default:
                    state <= S_IDLE;
            endcase
        end
    end

    // ---------------------------------------------------------------- read addresses
    always @(posedge clk) begin
        if (rst || go) begin
            w_raddr <= W_FIRST;
            i_raddr <= 0;
        end else begin
            if (w_re)
                w_raddr <= w_top ? w_raddr + W_JUMP : w_raddr - 1'b1;
            // Every group of output columns reads the whole input again.
            if (i_re)
                i_raddr <= (k_last && t == m_t - TONE) ? 0 : i_raddr + 1'b1;
        end
    end

    // Control for the array, delayed like the buffer data it belongs to.
    always @(posedge clk) begin
        if (rst) begin
            load_w   <= 1'b0;
            valid_in <= 1'b0;
            swap_in  <= 1'b0;
        end else begin
            load_w   <= w_re;
            valid_in <= i_re;
            swap_in  <= i_re && (t == 0);
        end
    end

    // ---------------------------------------------------------------- write side
    always @(posedge clk) begin
        if (rst || go) begin
            o_m     <= 0;
            o_k     <= 0;
            o_j     <= 0;
            o_base  <= 0;
            o_raddr <= 0;
        end else if (sum_valid) begin
            o_m     <= o_m_last ? 0 : o_m + ONE;
            o_raddr <= o_raddr + 1'b1;
            if (o_m_last) begin
                if (o_k_last) begin
                    o_k    <= 0;
                    o_j    <= o_j + ONE;
                    o_base <= o_raddr + 1'b1;
                end else begin
                    o_k     <= o_k + ONE;
                    o_raddr <= o_base;
                end
            end
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            o_we      <= 1'b0;
            o_waddr   <= 0;
            o_acc     <= 1'b0;
            o_we_last <= 1'b0;
        end else begin
            o_we      <= sum_valid;
            o_waddr   <= o_raddr;
            o_acc     <= o_re;
            o_we_last <= o_m_last && o_k_last && (o_j == jt - ONE);
        end
    end

    // ---------------------------------------------------------------- counters
    always @(posedge clk) begin
        if (rst || go) begin
            cnt_cycles   <= 0;
            cnt_w_reads  <= 0;
            cnt_i_reads  <= 0;
            cnt_o_reads  <= 0;
            cnt_o_writes <= 0;
        end else begin
            cnt_cycles   <= cnt_cycles   + {31'd0, busy};
            cnt_w_reads  <= cnt_w_reads  + {31'd0, w_re};
            cnt_i_reads  <= cnt_i_reads  + {31'd0, i_re};
            cnt_o_reads  <= cnt_o_reads  + {31'd0, o_re};
            cnt_o_writes <= cnt_o_writes + {31'd0, o_we};
        end
    end
endmodule

`default_nettype wire
