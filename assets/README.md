# Bundled evaluators and potentials

Small files that the paper's scores depend on; the code finds them automatically (docs/REPRODUCE.md, section 2).

| File | Size | Content |
|---|---|---|
| `fd_classifier/classifier.npz` | 1.9 MB | frozen MLP classifier (784–512–128–10) trained on the MNIST training set; FD uses its 128-dim hidden features |
| `fd_classifier/test_feature_stats.npz` | 130 KB | mean and covariance of those features on the MNIST test set (FD reference) |
| `eval_indep/mnist/clf.npz` | 1.8 MB | independent evaluator for MNIST (trained on half of the test set): `fd_indep`, improved precision / recall |
| `eval_indep/fashion_mnist/clf.npz` | 1.8 MB | the same for Fashion-MNIST |
| `sd_potentials/g_geo_n5000_eps{0.001,0.01,0.1}.npy` | 40 KB each | semidiscrete-OT potentials for the 5,000 MNIST training images at three temperatures |
