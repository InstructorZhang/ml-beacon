## Tests Running 

How to run tests: `pytest tests`

Tests result:

```
========================== test session starts ============================
platform linux -- Python 3.12.9, pytest-9.0.3, pluggy-1.7.0
plugins: platformdirs-4.16.0, anyio-4.16.0
collected 45 items

tests/api/test_app_initialization.py .                               [  2%]
tests/api/test_health_api.py .                                       [  4%]
tests/api/test_monitoring_api.py .........                           [ 24%]
tests/api/test_prediction_api.py .....                               [ 35%]
tests/monitoring/test_auc.py ..                                      [ 40%]
tests/monitoring/test_csi.py ..                                      [ 44%]
tests/monitoring/test_data_quality.py .                              [ 46%]
tests/monitoring/test_distribution_metrics.py ...                    [ 53%]
tests/monitoring/test_f1_score.py ..                                 [ 57%]
tests/monitoring/test_ks_score.py ..                                 [ 62%]
tests/monitoring/test_performance.py ..                              [ 66%]
tests/monitoring/test_psi.py ..                                      [ 71%]
tests/services/test_drift_service.py ......                          [ 84%]
tests/services/test_evaluation_service.py ..                         [ 88%]
tests/services/test_inference_service.py .....                       [100%]

======================= 45 passed, 1 warning in 4.47s =====================
```
