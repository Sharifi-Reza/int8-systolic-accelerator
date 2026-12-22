`default_nettype none

// N x N grid of PEs. Row i counts from the top, column j from the left.
//
//   activations and swap flags   left to right, one register per PE
//   partial sums                 top to bottom, starting from 0
//   weights (load_w)             top to bottom through the shadow registers,
//                                so the bottom row's weights go in first
//
// Inputs must already be skewed (input_skew.v), and column j's sum leaves j
// cycles after column 0's (output_deskew.v lines them up again).
module systolic_array #(
    parameter N   = 8,
    parameter DW  = 8,
    parameter PSW = 2*DW + $clog2(N)
) (
    input  wire             clk,
    input  wire             rst,
    input  wire             en,

    // one weight row per cycle: column j is w_in[j*DW +: DW]
    input  wire             load_w,
    input  wire [N*DW-1:0]  w_in,

    // left edge: row i is a_in[i*DW +: DW] and swap_in[i]
    input  wire [N*DW-1:0]  a_in,
    input  wire [N-1:0]     swap_in,
    input  wire             valid_in,   // belongs to the bottom row's activation

    // bottom edge: column j is ps_out[j*PSW +: PSW]
    output wire [N*PSW-1:0] ps_out,
    output wire             valid_out   // belongs to the last column's sum
);
    // Each PE's outputs are wires inside its own generate block, and the PEs to
    // the right and below read them by name. One wide bus for the whole grid
    // would mean the same hardware, but it makes Icarus very slow for N >= 8.
    genvar i, j;
    generate
        for (i = 0; i < N; i = i + 1) begin : row
            for (j = 0; j < N; j = j + 1) begin : col
                // Weights leaving the bottom row and activations leaving the last
                // column go nowhere, hence the lint switch.
                /* verilator lint_off UNUSEDSIGNAL */
                wire signed [DW-1:0]  w_i, a_i, w_o, a_o;
                wire signed [PSW-1:0] ps_i, ps_o;
                wire                  swap_i, swap_o;
                /* verilator lint_on UNUSEDSIGNAL */

                if (i == 0) begin : g_top
                    assign w_i  = w_in[j*DW +: DW];
                    assign ps_i = {PSW{1'b0}};
                end else begin : g_above
                    assign w_i  = row[i-1].col[j].w_o;
                    assign ps_i = row[i-1].col[j].ps_o;
                end

                if (j == 0) begin : g_edge
                    assign a_i    = a_in[i*DW +: DW];
                    assign swap_i = swap_in[i];
                end else begin : g_left
                    assign a_i    = row[i].col[j-1].a_o;
                    assign swap_i = row[i].col[j-1].swap_o;
                end

                pe #(.DW(DW), .PSW(PSW)) u_pe (
                    .clk(clk), .rst(rst), .en(en),
                    .load_w(load_w), .w_in(w_i), .w_out(w_o),
                    .a_in(a_i), .a_out(a_o),
                    .swap_in(swap_i), .swap_out(swap_o),
                    .ps_in(ps_i), .ps_out(ps_o)
                );

                if (i == N - 1) begin : g_bottom
                    assign ps_out[j*PSW +: PSW] = ps_o;
                end
            end
        end
    endgenerate

    // The valid bit walks along the bottom row beside the activations.
    delay_line #(.W(1), .D(N)) u_valid (
        .clk(clk), .rst(rst), .en(en), .d(valid_in), .q(valid_out)
    );
endmodule

`default_nettype wire
