      dataset               model  cv_roc_auc  test_roc_auc  test_accuracy  test_recall  test_specificity  test_f1
        heart logistic_regression       0.910         0.961          0.869        0.929             0.818    0.867
        heart                 svm       0.903         0.951          0.852        0.929             0.788    0.852
        heart       random_forest       0.903         0.947          0.869        0.929             0.818    0.867
        heart             xgboost       0.886         0.963          0.918        0.964             0.879    0.915
        heart            ensemble       0.903         0.959          0.869        0.929             0.818    0.867
     diabetes logistic_regression       0.845         0.810          0.708        0.667             0.730    0.615
     diabetes                 svm       0.849         0.810          0.708        0.500             0.820    0.545
     diabetes       random_forest       0.842         0.821          0.753        0.778             0.740    0.689
     diabetes             xgboost       0.841         0.820          0.747        0.778             0.730    0.683
     diabetes            ensemble       0.849         0.817          0.740        0.704             0.760    0.655
breast_cancer logistic_regression       0.995         0.996          0.974        0.952             0.986    0.964
breast_cancer                 svm       0.996         0.997          0.982        0.952             1.000    0.976
breast_cancer       random_forest       0.990         0.998          0.974        0.929             1.000    0.963
breast_cancer             xgboost       0.995         0.992          0.974        0.929             1.000    0.963
breast_cancer            ensemble       0.996         0.997          0.991        0.976             1.000    0.988

      dataset               model  threshold  tuned_accuracy  tuned_recall  tuned_specificity  tuned_f1
        heart logistic_regression      0.546           0.885         0.929              0.848     0.881
     diabetes            ensemble      0.403           0.727         0.815              0.680     0.677
breast_cancer            ensemble      0.499           0.991         0.976              1.000     0.988