`default_nettype none

// Input skew + N x N array + output de-skew: one aligned vector in, one aligned
// row of sums out, 2N - 1 enabled clock edges later.
//
// Schedule for the logic that drives it (s = cycle of a tile's first vector):
//   load_w is high for N cycles per tile, bottom weight row first
//   swap_in is high with the tile's first vector
//   the next tile's load may start in cycle s + 2N - 2, not earlier
//   the next tile may start in cycle s + max(M, 3N - 2)
//
// Keep en high and valid_in low when there is nothing to send. Dropping en
// freezes everything except weight loading. While en is low the outputs hold,
// so a row of sums counts only on a clock edge with both en and valid_out high.
module systolic_core #(
    parameter N   = 8,
    parameter DW  = 8,
    parameter PSW = 2*DW + $clog2(N)
) (
    input  wire             clk,
    input  wire             rst,
    input  wire             en,

    input  wire             load_w,
    input  wire [N*DW-1:0]  w_in,      // weight for column j: w_in[j*DW +: DW]

    input  wire             valid_in,
    input  wire             swap_in,
    input  wire [N*DW-1:0]  x_in,      // activation for row i: x_in[i*DW +: DW]

    output wire             valid_out,
    output wire [N*PSW-1:0] sum_out    // signed sum of column j: sum_out[j*PSW +: PSW]
);
    wire [N*DW-1:0]  a_skewed;
    wire [N-1:0]     swap_skewed;
    wire             valid_skewed;
    wire [N*PSW-1:0] ps_skewed;

    input_skew #(.N(N), .DW(DW)) u_skew (
        .clk(clk), .rst(rst), .en(en),
        .x_in(x_in), .swap_in(swap_in), .valid_in(valid_in),
        .a_out(a_skewed), .swap_out(swap_skewed), .valid_out(valid_skewed)
    );

    systolic_array #(.N(N), .DW(DW), .PSW(PSW)) u_array (
        .clk(clk), .rst(rst), .en(en),
        .load_w(load_w), .w_in(w_in),
        .a_in(a_skewed), .swap_in(swap_skewed), .valid_in(valid_skewed),
        .ps_out(ps_skewed), .valid_out(valid_out)
    );

    // valid_out needs no de-skew: it travels with the last column, which has none.
    output_deskew #(.N(N), .PSW(PSW)) u_deskew (
        .clk(clk), .rst(rst), .en(en),
        .ps_in(ps_skewed), .sum_out(sum_out)
    );
endmodule

`default_nettype wire
