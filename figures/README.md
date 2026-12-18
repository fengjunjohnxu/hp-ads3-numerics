# Figures

These plots use the numerical data in this release. Figures 1 and 3 are redrawn from the radial profiles. Figures 2 and 4 use the same layout and sample selection as the paper. Each image links to a vector PDF. [Rebuild the plots](../docs/reproduction.md#figures) using [the plotting script](../scripts/plot_figures.py) and the [PGFPlots templates](../scripts/plots/).

## 1. Winding field and binding potential

[![Figure 1. Normalized winding profile and absolute depth of the potential for five values of b.](figure1.png)](figure1.pdf)

The black solution at $b=1$ is analytic. The colored curves use cubic Hermite interpolation of the [collocation profiles](../data/raw/generic_b/collocation/profiles.csv). The open markers sample the [shooting solutions](../data/raw/generic_b/shooting/). Marker thinning is for display. The numerical comparison uses all common test radii.

## 2. The two tail coefficients

[![Figure 2. The potential amplitude becomes more negative and the scalar amplitude grows along the branch.](figure2.png)](figure2.pdf)

The lines join the [32 samples](../data/curves.csv). The filled circles are the selected numerical entries of [Table 1](../data/table1.csv). The diamonds mark the exact endpoint. The scalar amplitude axis is logarithmic.

## 3. The finite-temperature solution at $b=50$

[![Figure 3. Scalar and potential profiles as functions of scaled radius at b equal to 50.](figure3.png)](figure3.pdf)

The [extended AdS profiles](../data/raw/large_b/profiles.csv) give $r=\sqrt{\eta}\,\rho$ and $r_{1/2}\simeq0.575145$. The dashed lines show the half-density radius. The dotted line indicates $\mathcal U=-(b^2-1)/8$. The limiting [flat core](../data/raw/large_b/asymptotics/core_profile.csv) has $r_{1/2}\simeq0.574076$.

## 4. Normalized entropy

[![Figure 4. Normalized leading entropy increases as b increases and the temperature falls.](figure4.png)](figure4.pdf)

The ordinate is $(4kG_N/\beta_H)S=\eta$ to leading order. It uses the [same samples](../data/curves.csv) as Figure 2. Filled circles highlight a subset for legibility.
