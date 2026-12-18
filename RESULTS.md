# Recognition by label

Both models use the same 26,000 held-out frames. Each row reports F1, the harmonic mean of precision and recall. A class with a high score can still be difficult for a new wearer. The recordings do not identify individual wearers.

| Label | Test frames | ANN F1 | Random forest F1 |
| --- | ---: | ---: | ---: |
| Domain Expansion Infinite Void | 1,500 | 0.5104 | 1.0000 |
| Hug | 3,000 | 0.9963 | 0.9995 |
| Multi-Shadow Clone Jutsu | 1,500 | 0.9813 | 1.0000 |
| book | 3,000 | 1.0000 | 1.0000 |
| fist | 1,500 | 0.8364 | 0.6905 |
| house | 3,500 | 0.9976 | 0.9996 |
| my name is | 500 | 0.9470 | 0.9804 |
| namaste | 1,000 | 1.0000 | 1.0000 |
| ok | 1,500 | 0.7376 | 0.8879 |
| open_hand | 1,500 | 0.8843 | 0.8106 |
| peace | 1,500 | 0.9287 | 0.9636 |
| point | 1,000 | 0.8101 | 0.6319 |
| rest | 1,000 | 1.0000 | 1.0000 |
| thumbs_up | 1,000 | 0.9802 | 0.9904 |
| what is the time | 3,000 | 0.9909 | 1.0000 |
| macro avg | 26,000 | 0.9067 | 0.9303 |

## Reproducing the run

Use the [training instructions](README.md#try-the-data) and run each model separately. The seed is 42 and the ANN uses 20 epochs. The reported CPU run used Python 3.12, TensorFlow CPU 2.22.0, Keras 3.16.0, NumPy 2.5.5 and scikit-learn 1.10.0. TensorFlow results may vary across hardware and backend implementations.

The classifier sees one paired frame per prediction. The live application adds confidence and timing rules after inference. Those rules are excluded from these metrics.
