`default_nettype none

// Delays column j by N - 1 - j cycles, so that the N sums of one vector leave
// in the same cycle. The last column is not delayed.
module output_deskew #(
    parameter N   = 8,
    parameter PSW = 19
) (
    input  wire             clk,
    input  wire             rst,
    input  wire             en,
    input  wire [N*PSW-1:0] ps_in,    // column j is ps_in[j*PSW +: PSW], j cycles late
    output wire [N*PSW-1:0] sum_out   // all columns belong to the same vector
);
    genvar j;
    generate
        for (j = 0; j < N; j = j + 1) begin : col
            delay_line #(.W(PSW), .D(N - 1 - j)) u_delay (
                .clk(clk), .rst(rst), .en(en),
                .d(ps_in[j*PSW +: PSW]),
                .q(sum_out[j*PSW +: PSW])
            );
        end
    endgenerate
endmodule

`default_nettype wire
