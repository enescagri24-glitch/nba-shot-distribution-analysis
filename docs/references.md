# References

Numbering follows the reference list of the written paper.

1. J. Kubatko, D. Oliver, K. Pelton, and D. T. Rosenbaum, "A starting point for analyzing basketball statistics," *J. Quant. Anal. Sports*, vol. 3, no. 3, art. 1, 2007, doi: 10.2202/1559-0410.1070. *(possession estimate; ORtg definition)*
2. B. Skinner, "The price of anarchy in basketball," *J. Quant. Anal. Sports*, vol. 6, no. 1, art. 3, 2010, doi: 10.2202/1559-0410.1217. *(motivation: shot allocation among players; not tested here)*
3. A. O. Hirschman, "The paternity of an index," *Amer. Econ. Rev.*, vol. 54, no. 5, p. 761, Sep. 1964. *(origin of the Herfindahl-Hirschman index; bibliographic data checked through secondary sources only)*
4. Y. Mundlak, "On the pooling of time series and cross section data," *Econometrica*, vol. 46, no. 1, pp. 69-85, 1978, doi: 10.2307/1913646. *(within vs between decomposition)*
5. S. Patel, "nba_api: An API client package to access the APIs for NBA.com," GitHub repository, v1.11.4. <https://github.com/swar/nba_api> (accessed Dec. 19, 2026). *(data access)*
6. D. B. Rubin, "Inference and missing data," *Biometrika*, vol. 63, no. 3, pp. 581-592, 1976, doi: 10.1093/biomet/63.3.581. *(missing-data mechanisms)*
7. S. van Buuren and K. Groothuis-Oudshoorn, "mice: Multivariate imputation by chained equations in R," *J. Stat. Softw.*, vol. 45, no. 3, pp. 1-67, 2011, doi: 10.18637/jss.v045.i03. *(chained-equations imputation)*
8. F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825-2830, 2011. *(software)*
9. P. M. Aronow, C. Samii, and V. A. Assenova, "Cluster-robust variance estimation for dyadic data," *Political Anal.*, vol. 23, no. 4, pp. 564-577, 2015, doi: 10.1093/pan/mpv018. *(standard errors for observations that share a team)*
10. T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*, 2nd ed. New York, NY, USA: Springer, 2009, doi: 10.1007/978-0-387-84858-7. *(regression, regularization, PCA, cross-validation)*
11. L. van der Maaten and G. Hinton, "Visualizing data using t-SNE," *J. Mach. Learn. Res.*, vol. 9, pp. 2579-2605, 2008. *(t-SNE, used for visualization only)*
12. H. Zou and T. Hastie, "Regularization and variable selection via the elastic net," *J. Roy. Stat. Soc. B*, vol. 67, no. 2, pp. 301-320, 2005, doi: 10.1111/j.1467-9868.2005.00503.x. *(elastic net)*

**A note on novelty.** No peer-reviewed source applying the HHI to team-game shot shares was found while preparing the study; the
within-team-centred, team-game HHI used here is this project's own operationalisation. Analytics blog posts use HHI-type measures at
team-season level, which is a different quantity.

For the data source and software attributions see [`data-and-attribution.md`](data-and-attribution.md).
