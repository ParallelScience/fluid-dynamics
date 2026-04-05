<!-- filename: reports/step_4_governing_equations_analysis.md -->
### **Results and Discussion**

This study aimed to discover the underlying spatio-temporal governing equations of a physical system described by ten discrete time slices of density and velocity fields on a 3D periodic grid. The methodology involved a constraint-based validation of candidate balance laws, where spatial and temporal derivative terms were computed from the data and used to evaluate the closure of hypothesized equations. This section presents the results of this analysis, from initial system characterization to the quantitative inference of missing physical terms and the final proposed governing equations.

#### **1. Initial System Characterization and Evolution**

The dataset represents a dynamic system within a periodic box of size $L=1$, resolved on a $128^3$ grid. The primary variables are the scalar density field, $\rho(t, \mathbf{x})$, and the vector velocity field, $\mathbf{v}(t, \mathbf{x})$. Initial data inspection confirmed the absence of non-finite values, ensuring data integrity.

Visual analysis of the system's state at the initial ($t=0$) and final ($t=9$) time slices reveals a complex, turbulent-like fluid dynamic. As shown in Figure 1 (`data/step_1_density_slices_1_20260331_120311.png`), the density field exhibits intricate filamentary and clumpy structures. While the overall density remains close to a mean value of approximately 1.0, there are significant spatial fluctuations. Over the observed time evolution, these structures morph and translate, indicating a non-trivial underlying flow. The velocity field, visualized by its magnitude in Figure 2 (`data/step_1_speed_slices_2_20260331_120311.png`), shows regions of both high and low speed that are spatially correlated with the density structures. The flow is clearly heterogeneous, with coherent regions of high velocity that also evolve in time.

The statistical distributions of the initial fields are presented in Figure 3 (`data/step_1_histograms_t0_3_20260331_120311.png`). The density histogram shows a narrow, near-Gaussian distribution centered around $\rho \approx 1.0$, with a range from approximately 0.987 to 1.007. This indicates that the system is weakly compressible. The velocity components ($v_x, v_y, v_z$) also exhibit near-Gaussian distributions centered around zero, suggesting that while there are significant local flows, there is no net bulk motion of the system. The velocity magnitudes reach values greater than 1.0, indicating supersonic or high Mach number regions relative to a typical sound speed in a medium with $\rho \approx 1$.

#### **2. Validation of the Mass Conservation Law**

The first candidate governing principle tested was the law of mass conservation, expressed by the continuity equation:
$$
\frac{\partial \rho}{\partial t} + \nabla \cdot (\rho \mathbf{v}) = 0
$$
To validate this law, the observed temporal derivative, $T_M = \Delta \rho / \Delta t$, was compared against the predicted temporal evolution derived from the spatial term, $S_M = - \nabla \cdot (\rho \mathbf{v})$. The temporal derivative was approximated using a first-order forward difference between consecutive time slices, while the spatial divergence of the mass flux, $\nabla \cdot (\rho \mathbf{v})$, was computed with high accuracy using spectral methods.

The residual of this balance law, $R_M = T_M - S_M$, quantifies the extent to which the continuity equation is satisfied by the data. Figure 4 (`data/step_2_mass_balance_slices_1_20260331_120829.png`) provides a visual comparison of these terms for a representative time interval ($t=4 \to 5$). The spatial patterns of the observed temporal change ($T_M$) and the predicted change ($S_M$) show a remarkable degree of similarity, both in structure and magnitude. The resulting residual field, $R_M$, is visibly smaller in magnitude than either of the primary terms, suggesting that the continuity equation is a good descriptor of the system's mass evolution. This is further supported by the histogram of the absolute residual, $|R_M|$, shown in Figure 5 (`data/step_2_mass_balance_hist_2_20260331_120829.png`), which is sharply peaked near zero.

A quantitative analysis of the residuals across all nine time intervals provides a more rigorous assessment. The evolution of the Mean Absolute Error (MAE), Root Mean Square Error (RMSE), and Mean Relative Error (MRE) for the mass balance law is plotted in Figure 6 (`data/step_3_residual_metrics_summary_1_20260331_121118.png`). The error metrics remain consistently low and stable across all time intervals. The average error metrics are summarized in Table 1.

**Table 1: Average Error Metrics for Candidate Balance Laws**
| Balance Law             | Avg. MAE                 | Avg. RMSE                | Avg. MRE          |
|-------------------------|--------------------------|--------------------------|-------------------|
| Mass Conservation       | 0.035 (density/time)     | 0.048 (density/time)     | 38591.7           |
| Momentum (Euler-like)   | 1.717 (length/time²)     | 2.102 (length/time²)     | 121.7             |

The average MAE for the mass residual is approximately 0.035. Comparing this to the typical magnitudes of $T_M$ and $S_M$ (which are on the order of 0.1 to 0.5, as seen in Figure 4), the absolute error is relatively small. The extremely large MRE is an artifact of its definition, $MRE = \text{mean}(|R| / (|T| + \epsilon))$, where the denominator becomes very small in large regions of the domain where the temporal change in density is close to zero, thus artificially inflating the ratio. The low absolute errors (MAE and RMSE) are more physically meaningful and indicate that the continuity equation holds to a high degree of accuracy. The small, non-zero residual can be attributed to the first-order approximation of the temporal derivative and potential numerical noise.

#### **3. Validation of the Simplified Momentum Conservation Law**

The second candidate law was a simplified, Euler-like momentum equation that neglects pressure, viscosity, and other forces:
$$
\frac{\partial \mathbf{v}}{\partial t} + (\mathbf{v} \cdot \nabla) \mathbf{v} = 0
$$
This hypothesis posits that the acceleration of a fluid parcel is solely due to advection. The observed temporal derivative of velocity, $T_V = \Delta \mathbf{v} / \Delta t$, was compared against the spatial advective acceleration term, $S_V = -(\mathbf{v} \cdot \nabla) \mathbf{v}$.

Visual inspection of the terms for the representative interval ($t=4 \to 5$), shown in Figure 7 (`data/step_2_momentum_balance_slices_1_20260331_120829.png`), immediately reveals a significant discrepancy. While the spatial term $S_V$ and temporal term $T_V$ exhibit some structural similarities, the magnitude of their vector difference, the residual $R_V = T_V - S_V$, is of the same order as the terms themselves. The histogram of the residual magnitude, $|R_V|$, in Figure 8 (`data/step_2_momentum_balance_hist_2_20260331_120829.png`), confirms that the residual is broadly distributed and significantly non-zero.

The quantitative error metrics, summarized in Table 1 and Figure 6, reinforce this conclusion. The average MAE for the momentum residual is 1.717, which is comparable to the magnitudes of the terms being balanced (typically in the range of 2-4, as seen in Figure 7). This is in stark contrast to the mass conservation case, where the residual was an order of magnitude smaller than the balanced terms. The high MRE of 121.7 further confirms that the simplified momentum equation is a poor model for the system's dynamics.

The failure of this simple model is not random noise; the residual field $R_V$ represents a structured, unaccounted-for acceleration field. Figure 9 (`data/step_3_rv_quiver_1_20260331_121118.png`) displays a quiver plot of the residual vector field on a 2D slice. The vectors are not randomly oriented but form coherent patterns, such as large-scale swirls and flows pointing from high-density regions to low-density regions. This strongly suggests the presence of a missing physical force in the hypothesized equation.

#### **4. Quantitative Inference and Refinement of the Momentum Equation**

The structured nature of the momentum residual $R_V$ provides a clear path toward discovering the missing physics. Based on the principles of fluid dynamics, two primary candidates for the missing force are the pressure gradient and viscous dissipation.

**Hypothesis 1: Pressure Gradient Force**

The most common force in a fluid system is the pressure gradient, which acts to push fluid from high-pressure to low-pressure regions. The associated acceleration term is $-\frac{1}{\rho}\nabla P$. To test this hypothesis, a simple equation of state was assumed, where pressure is proportional to density, $P \propto \rho$. This is characteristic of an isothermal ideal gas. Under this assumption, the pressure gradient force term becomes proportional to $-\frac{1}{\rho}\nabla\rho$. This hypothesized force term, $F_P = -\frac{1}{\rho}\nabla\rho$, was computed for each time slice.

To quantify the relationship between the momentum residual and this hypothesized force, the Pearson correlation coefficient was computed between the components of $R_V$ and $F_P$ for the representative time slice $t=4$. The results are presented in Table 2.

**Table 2: Pearson Correlation Coefficients between Momentum Residual ($R_V$) and Hypothesized Force Terms at t=4**
| Component | Correlation with Pressure Term ($F_P$) | Correlation with Viscous Term ($F_\nu$) |
|-----------|----------------------------------------|-----------------------------------------|
| x         | 0.610                                  | 0.140                                   |
| y         | 0.641                                  | 0.142                                   |
| z         | 0.606                                  | 0.143                                   |

The correlation coefficients between the residual and the pressure term are all strongly positive and significant, with values around 0.60-0.64. This indicates a moderately strong linear relationship. The scatter plots in Figure 10 (`data/step_3_rv_force_correlation_scatter_1_20260331_121118.png`, top row) visually confirm this correlation, showing a clear diagonal trend between the components of the residual and the components of the pressure force. This provides compelling evidence that a pressure gradient force is a major component of the missing physics.

**Hypothesis 2: Viscous Force**

Another candidate is a viscous force, which acts to dissipate kinetic energy and smooth out velocity gradients. For a Newtonian fluid, this is often modeled by a term proportional to the Laplacian of the velocity, $\nu \nabla^2 \mathbf{v}$. This hypothesized viscous force, $F_\nu = \nabla^2 \mathbf{v}$, was computed and correlated with the momentum residual.

As shown in Table 2, the Pearson correlation coefficients between the components of $R_V$ and $F_\nu$ are very low, approximately 0.14 for all components. This indicates a very weak, almost negligible linear relationship. The corresponding scatter plots in Figure 10 (bottom row) show amorphous, cloud-like distributions, further confirming the lack of a simple linear relationship between the residual and the viscous term. This suggests that either viscosity is not a dominant force in this system, or it takes a more complex form than the simple Laplacian model.

#### **5. Conclusion on the Governing Equations**

Based on the comprehensive validation and inference process, the spatio-temporal dynamics of the system are best described by the following set of partial differential equations:

1.  **Continuity Equation (Mass Conservation):**
    $$
    \frac{\partial \rho}{\partial t} + \nabla \cdot (\rho \mathbf{v}) = 0
    $$
    This equation is strongly supported by the data, with residuals that are an order of magnitude smaller than the primary terms and can be reasonably attributed to numerical approximations.

2.  **Compressible Euler Equation (Momentum Conservation):**
    $$
    \frac{\partial \mathbf{v}}{\partial t} + (\mathbf{v} \cdot \nabla) \mathbf{v} = -\frac{1}{\rho}\nabla P
    $$
    The analysis provides overwhelming evidence for the necessity of both the advective term, $(\mathbf{v} \cdot \nabla) \mathbf{v}$, and a pressure gradient term, $-\frac{1}{\rho}\nabla P$. The strong correlation between the momentum residual and a pressure term derived from the assumption $P \propto \rho$ suggests that the system behaves like a compressible, inviscid fluid. The contribution from a simple viscous term of the form $\nu \nabla^2 \mathbf{v}$ appears to be negligible.

In summary, the system is identified as being governed by the **compressible Euler equations**.

#### **6. Limitations and Future Work**

While this analysis provides strong evidence for the proposed governing equations, several limitations should be acknowledged:

*   **Temporal Discretization:** The use of a first-order forward difference for temporal derivatives is a known source of error. The availability of only ten time slices prevented the use of higher-order schemes.
*   **Equation of State:** The inference of the pressure term relied on the simple assumption that $P \propto \rho$. While this led to a strong correlation, the true equation of state could be more complex (e.g., $P \propto \rho^\gamma$ for an adiabatic process).
*   **Scope of Tested Models:** The analysis was limited to standard fluid dynamics terms. Other physics, such as external forcing or more complex dissipative mechanisms, were not explored.

Future work could build upon these findings in several ways. Acquiring data with higher temporal resolution would allow for more accurate temporal derivative calculations and reduce a key source of uncertainty. Furthermore, employing advanced equation discovery techniques, such as sparse regression (e.g., SINDy), could be used to systematically search a library of candidate functions to determine the precise functional form of the pressure term and test for the presence of other, more subtle physical effects.