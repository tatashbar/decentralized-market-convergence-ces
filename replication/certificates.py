"""Integer data for the explicit period-four economies. Indices start at 0.

The exponent sign s is sign(1-sigma). The two data sets share the same
price template and endowment and spending rules from the paper.
"""

UNIFORM = (
    ((10, -5, 9, -15),
     (-12, 16, -10, 6),
     (6, 1, -5, -3),
     (2, 4, -3, -5)),
    tuple((i, h, d, -1) for i,h,d in (
        (0,0,1), (0,1,2), (0,1,3), (0,3,0),
        (1,0,0), (1,0,1), (1,1,1), (1,2,1),
        (1,2,3), (1,3,0), (1,3,3), (2,0,1),
        (2,1,1), (2,3,3), (3,1,1), (3,2,0)))
)

MIXED = (
    ((8, -13, 4, 1),
     (14, -7, 1, -9)),
    ((0,0,2,1), (0,1,0,-1), (0,1,1,-1), (1,0,0,-1),
     (1,0,1,1), (1,0,3,-1), (1,1,1,-1), (1,1,3,-1))
)
