`default_nettype none

// One processing element of the weight-stationary array.
//
// Every enabled cycle:  ps_out <= ps_in + a_in * w,  and a_in moves right.
// The weight is double buffered. load_w shifts the shadow register, which is
// also the weight chain down the column (bottom row's weight goes in first).
// swap_in arrives with the first activation of a new tile, and that same
// activation already uses the shadow weight.
//
// load_w does not depend on en. When load_w and swap_in fall in the same cycle,
// the swap takes the shadow value from before the clock edge.
module pe #(
    parameter DW  = 8,   // activation and weight width
    parameter PSW = 19   // partial-sum width, 2*DW + ceil(log2(N)); 19 is N = 8
) (
    input  wire                  clk,
    input  wire                  rst,      // synchronous, active high
    input  wire                  en,

    // weight chain, top to bottom
    input  wire                  load_w,
    input  wire signed [DW-1:0]  w_in,
    output wire signed [DW-1:0]  w_out,

    // activation and swap flag, left to right
    input  wire signed [DW-1:0]  a_in,
    output reg  signed [DW-1:0]  a_out,
    input  wire                  swap_in,
    output reg                   swap_out,

    // partial sum, top to bottom
    input  wire signed [PSW-1:0] ps_in,
    output reg  signed [PSW-1:0] ps_out
);
    reg signed [DW-1:0] w_shadow;
    reg signed [DW-1:0] w_active;

    // Every operand below is signed. One unsigned operand would make Verilog
    // treat the whole expression as unsigned and break negative values.
    wire signed [DW-1:0]   w    = swap_in ? w_shadow : w_active;
    wire signed [2*DW-1:0] prod = a_in * w;

    assign w_out = w_shadow;

    always @(posedge clk) begin
        if (rst)
            w_shadow <= {DW{1'b0}};
        else if (load_w)
            w_shadow <= w_in;
    end

    always @(posedge clk) begin
        if (rst) begin
            w_active <= {DW{1'b0}};
            a_out    <= {DW{1'b0}};
            swap_out <= 1'b0;
            ps_out   <= {PSW{1'b0}};
        end else if (en) begin
            w_active <= w;
            a_out    <= a_in;
            swap_out <= swap_in;
            // prod is narrower than ps_in on purpose: it is signed, so it is sign-extended.
            /* verilator lint_off WIDTHEXPAND */
            ps_out   <= ps_in + prod;
            /* verilator lint_on WIDTHEXPAND */
        end
    end
endmodule

`default_nettype wire
