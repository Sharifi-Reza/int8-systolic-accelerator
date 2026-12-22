`default_nettype none

// Delays row i by i cycles, so that each activation meets the partial sum of
// its own vector. The swap flag is delayed with the activations.
//
// The valid bit is needed only where sums leave the array, which is the bottom
// row, so there is one valid bit and it gets the bottom row's delay.
module input_skew #(
    parameter N  = 8,
    parameter DW = 8
) (
    input  wire            clk,
    input  wire            rst,
    input  wire            en,

    // one aligned vector: row i is x_in[i*DW +: DW]
    input  wire [N*DW-1:0] x_in,
    input  wire            swap_in,
    input  wire            valid_in,

    // skewed: row i is i cycles late
    output wire [N*DW-1:0] a_out,
    output wire [N-1:0]    swap_out,
    output wire            valid_out    // N - 1 cycles late, like the bottom row
);
    genvar i;
    generate
        for (i = 0; i < N; i = i + 1) begin : row
            delay_line #(.W(DW + 1), .D(i)) u_delay (
                .clk(clk), .rst(rst), .en(en),
                .d({swap_in, x_in[i*DW +: DW]}),
                .q({swap_out[i], a_out[i*DW +: DW]})
            );
        end
    endgenerate

    delay_line #(.W(1), .D(N - 1)) u_valid (
        .clk(clk), .rst(rst), .en(en), .d(valid_in), .q(valid_out)
    );
endmodule

`default_nettype wire
