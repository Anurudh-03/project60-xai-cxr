# Project 60 — Sample Predictions Export

## 1. Source File Summary (`external_predictions.csv.gz`)

- **File inspected:** `E:\mdpux\project60-xai-cxr\evalution\results\preds\external_predictions.csv.gz` *(note: identical copies also exist under `analysis/results/preds/`, `lime and shap/results/preds/`, and `Swin/results/preds/`; `signal/results/preds/` does not exist)*
- **Calibration thresholds source:** `E:\mdpux\project60-xai-cxr\evalution\results\calibration.json`
- **Columns:** `['image_id', 'target', 'label', 'p_densenet', 'p_swin', 'p_effnet', 'ens_prob']`
- **Total rows:** `135000`
- **Unique `image_id`:** `15000`

## 2. Prefix Mapping for `overlays.png` (from `signal/results/subsets/A.csv` & `B.csv`)

| prefix | n_matches_in_A | in_B | full_image_id |
| --- | --- | --- | --- |
| 1951e0eba7 | 1 | False | 1951e0eba7c68aa1fbd6d723f19ee7c4 |
| 70485d0ffe | 1 | False | 70485d0ffe6e2b1d90b6127c5c023f18 |
| 714e4c788c | 1 | False | 714e4c788c40892e9a5500e4fde9c753 |
| a84777df72 | 1 | False | a84777df727ba6ea0d556e914e83e530 |
| c42997b00e | 1 | False | c42997b00e59f4523788aa9fbe1f7526 |
| dcb081bb5e | 1 | False | dcb081bb5e1dac41000e96fc37c8c322 |

## 3. Sample Predictions for the 6 `overlays.png` Images

### Image `1951e0eba7c68aa1fbd6d723f19ee7c4` (`overlays.png`)

| image_id | target | label | p_densenet | p_swin | p_effnet | ens_prob | threshold | pred | correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1951e0eba7c68aa1fbd6d723f19ee7c4 | Atelectasis | 0 | 0.078507 | 0.073962 | 0.064300 | 0.072256 | 0.097140 | 0 | 1 |
| 1951e0eba7c68aa1fbd6d723f19ee7c4 | Cardiomegaly | 0 | 0.032154 | 0.028026 | 0.016134 | 0.025438 | 0.018560 | 1 | 0 |
| 1951e0eba7c68aa1fbd6d723f19ee7c4 | Consolidation | 0 | 0.049327 | 0.065661 | 0.063425 | 0.059471 | 0.040447 | 1 | 0 |
| 1951e0eba7c68aa1fbd6d723f19ee7c4 | Infiltration | 0 | 0.141414 | 0.172910 | 0.080734 | 0.131686 | 0.129361 | 1 | 0 |
| 1951e0eba7c68aa1fbd6d723f19ee7c4 | Nodule/Mass | 1 | 0.530323 | 0.864919 | 0.680902 | 0.692048 | 0.040037 | 1 | 1 |
| 1951e0eba7c68aa1fbd6d723f19ee7c4 | Pleural effusion | 1 | 0.712785 | 0.627980 | 0.278488 | 0.539751 | 0.074871 | 1 | 1 |
| 1951e0eba7c68aa1fbd6d723f19ee7c4 | Pleural thickening | 1 | 0.030491 | 0.057296 | 0.043919 | 0.043902 | 0.027031 | 1 | 1 |
| 1951e0eba7c68aa1fbd6d723f19ee7c4 | Pneumothorax | 0 | 0.019647 | 0.013044 | 0.024231 | 0.018974 | 0.023629 | 0 | 1 |
| 1951e0eba7c68aa1fbd6d723f19ee7c4 | Pulmonary fibrosis | 0 | 0.032452 | 0.030181 | 0.018365 | 0.026999 | 0.018974 | 1 | 0 |

### Image `70485d0ffe6e2b1d90b6127c5c023f18` (`overlays.png`)

| image_id | target | label | p_densenet | p_swin | p_effnet | ens_prob | threshold | pred | correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 70485d0ffe6e2b1d90b6127c5c023f18 | Atelectasis | 1 | 0.009325 | 0.035993 | 0.024874 | 0.023397 | 0.097140 | 0 | 0 |
| 70485d0ffe6e2b1d90b6127c5c023f18 | Cardiomegaly | 1 | 0.048111 | 0.029823 | 0.059620 | 0.045852 | 0.018560 | 1 | 1 |
| 70485d0ffe6e2b1d90b6127c5c023f18 | Consolidation | 0 | 0.013887 | 0.036336 | 0.033928 | 0.028050 | 0.040447 | 0 | 1 |
| 70485d0ffe6e2b1d90b6127c5c023f18 | Infiltration | 0 | 0.096433 | 0.188383 | 0.142869 | 0.142561 | 0.129361 | 1 | 0 |
| 70485d0ffe6e2b1d90b6127c5c023f18 | Nodule/Mass | 1 | 0.036747 | 0.225134 | 0.031683 | 0.097855 | 0.040037 | 1 | 1 |
| 70485d0ffe6e2b1d90b6127c5c023f18 | Pleural effusion | 0 | 0.045661 | 0.046116 | 0.031311 | 0.041029 | 0.074871 | 0 | 1 |
| 70485d0ffe6e2b1d90b6127c5c023f18 | Pleural thickening | 0 | 0.045351 | 0.095412 | 0.063715 | 0.068159 | 0.027031 | 1 | 0 |
| 70485d0ffe6e2b1d90b6127c5c023f18 | Pneumothorax | 0 | 0.017850 | 0.014943 | 0.010869 | 0.014554 | 0.023629 | 0 | 1 |
| 70485d0ffe6e2b1d90b6127c5c023f18 | Pulmonary fibrosis | 0 | 0.020780 | 0.036250 | 0.021974 | 0.026335 | 0.018974 | 1 | 0 |

### Image `714e4c788c40892e9a5500e4fde9c753` (`overlays.png`)

| image_id | target | label | p_densenet | p_swin | p_effnet | ens_prob | threshold | pred | correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 714e4c788c40892e9a5500e4fde9c753 | Atelectasis | 0 | 0.063608 | 0.068746 | 0.080825 | 0.071059 | 0.097140 | 0 | 1 |
| 714e4c788c40892e9a5500e4fde9c753 | Cardiomegaly | 1 | 0.009638 | 0.008192 | 0.017887 | 0.011906 | 0.018560 | 0 | 0 |
| 714e4c788c40892e9a5500e4fde9c753 | Consolidation | 1 | 0.093361 | 0.099414 | 0.129525 | 0.107433 | 0.040447 | 1 | 1 |
| 714e4c788c40892e9a5500e4fde9c753 | Infiltration | 0 | 0.266926 | 0.241752 | 0.153178 | 0.220619 | 0.129361 | 1 | 0 |
| 714e4c788c40892e9a5500e4fde9c753 | Nodule/Mass | 0 | 0.747397 | 0.573258 | 0.158801 | 0.493152 | 0.040037 | 1 | 0 |
| 714e4c788c40892e9a5500e4fde9c753 | Pleural effusion | 0 | 0.043035 | 0.017154 | 0.027681 | 0.029290 | 0.074871 | 0 | 1 |
| 714e4c788c40892e9a5500e4fde9c753 | Pleural thickening | 0 | 0.039005 | 0.060851 | 0.133004 | 0.077620 | 0.027031 | 1 | 0 |
| 714e4c788c40892e9a5500e4fde9c753 | Pneumothorax | 0 | 0.020539 | 0.014943 | 0.018631 | 0.018038 | 0.023629 | 0 | 1 |
| 714e4c788c40892e9a5500e4fde9c753 | Pulmonary fibrosis | 1 | 0.067852 | 0.051479 | 0.151915 | 0.090416 | 0.018974 | 1 | 1 |

### Image `a84777df727ba6ea0d556e914e83e530` (`overlays.png`)

| image_id | target | label | p_densenet | p_swin | p_effnet | ens_prob | threshold | pred | correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a84777df727ba6ea0d556e914e83e530 | Atelectasis | 0 | 0.016639 | 0.011807 | 0.021251 | 0.016566 | 0.097140 | 0 | 1 |
| a84777df727ba6ea0d556e914e83e530 | Cardiomegaly | 0 | 0.009237 | 0.021783 | 0.019733 | 0.016918 | 0.018560 | 0 | 1 |
| a84777df727ba6ea0d556e914e83e530 | Consolidation | 0 | 0.019510 | 0.010480 | 0.020018 | 0.016669 | 0.040447 | 0 | 1 |
| a84777df727ba6ea0d556e914e83e530 | Infiltration | 0 | 0.252715 | 0.123055 | 0.095301 | 0.157024 | 0.129361 | 1 | 0 |
| a84777df727ba6ea0d556e914e83e530 | Nodule/Mass | 0 | 0.041302 | 0.024803 | 0.041233 | 0.035779 | 0.040037 | 0 | 1 |
| a84777df727ba6ea0d556e914e83e530 | Pleural effusion | 0 | 0.011342 | 0.010712 | 0.023213 | 0.015089 | 0.074871 | 0 | 1 |
| a84777df727ba6ea0d556e914e83e530 | Pleural thickening | 1 | 0.013156 | 0.014270 | 0.018676 | 0.015367 | 0.027031 | 0 | 0 |
| a84777df727ba6ea0d556e914e83e530 | Pneumothorax | 0 | 0.024979 | 0.014029 | 0.015048 | 0.018019 | 0.023629 | 0 | 1 |
| a84777df727ba6ea0d556e914e83e530 | Pulmonary fibrosis | 0 | 0.021123 | 0.012547 | 0.018631 | 0.017433 | 0.018974 | 0 | 1 |

### Image `c42997b00e59f4523788aa9fbe1f7526` (`overlays.png`)

| image_id | target | label | p_densenet | p_swin | p_effnet | ens_prob | threshold | pred | correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| c42997b00e59f4523788aa9fbe1f7526 | Atelectasis | 0 | 0.073486 | 0.061986 | 0.053257 | 0.062910 | 0.097140 | 0 | 1 |
| c42997b00e59f4523788aa9fbe1f7526 | Cardiomegaly | 0 | 0.011612 | 0.008602 | 0.011573 | 0.010596 | 0.018560 | 0 | 1 |
| c42997b00e59f4523788aa9fbe1f7526 | Consolidation | 0 | 0.044532 | 0.051479 | 0.078587 | 0.058199 | 0.040447 | 1 | 0 |
| c42997b00e59f4523788aa9fbe1f7526 | Infiltration | 0 | 0.099274 | 0.173086 | 0.125452 | 0.132604 | 0.129361 | 1 | 0 |
| c42997b00e59f4523788aa9fbe1f7526 | Nodule/Mass | 1 | 0.503271 | 0.674731 | 0.487064 | 0.555022 | 0.040037 | 1 | 1 |
| c42997b00e59f4523788aa9fbe1f7526 | Pleural effusion | 0 | 0.095091 | 0.068589 | 0.044435 | 0.069371 | 0.074871 | 0 | 1 |
| c42997b00e59f4523788aa9fbe1f7526 | Pleural thickening | 0 | 0.087196 | 0.093101 | 0.100804 | 0.093700 | 0.027031 | 1 | 0 |
| c42997b00e59f4523788aa9fbe1f7526 | Pneumothorax | 0 | 0.023026 | 0.028364 | 0.009726 | 0.020372 | 0.023629 | 0 | 1 |
| c42997b00e59f4523788aa9fbe1f7526 | Pulmonary fibrosis | 1 | 0.054855 | 0.076617 | 0.039624 | 0.057032 | 0.018974 | 1 | 1 |

### Image `dcb081bb5e1dac41000e96fc37c8c322` (`overlays.png`)

| image_id | target | label | p_densenet | p_swin | p_effnet | ens_prob | threshold | pred | correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dcb081bb5e1dac41000e96fc37c8c322 | Atelectasis | 1 | 0.071404 | 0.027429 | 0.078587 | 0.059140 | 0.097140 | 0 | 0 |
| dcb081bb5e1dac41000e96fc37c8c322 | Cardiomegaly | 0 | 0.022548 | 0.012068 | 0.066236 | 0.033617 | 0.018560 | 1 | 0 |
| dcb081bb5e1dac41000e96fc37c8c322 | Consolidation | 1 | 0.081134 | 0.022693 | 0.027879 | 0.043902 | 0.040447 | 1 | 1 |
| dcb081bb5e1dac41000e96fc37c8c322 | Infiltration | 0 | 0.156044 | 0.178794 | 0.157016 | 0.163951 | 0.129361 | 1 | 0 |
| dcb081bb5e1dac41000e96fc37c8c322 | Nodule/Mass | 0 | 0.056866 | 0.047432 | 0.036756 | 0.047018 | 0.040037 | 1 | 0 |
| dcb081bb5e1dac41000e96fc37c8c322 | Pleural effusion | 0 | 0.323858 | 0.088729 | 0.103831 | 0.172139 | 0.074871 | 1 | 0 |
| dcb081bb5e1dac41000e96fc37c8c322 | Pleural thickening | 0 | 0.047245 | 0.035822 | 0.022720 | 0.035263 | 0.027031 | 1 | 0 |
| dcb081bb5e1dac41000e96fc37c8c322 | Pneumothorax | 0 | 0.041396 | 0.032035 | 0.047209 | 0.040213 | 0.023629 | 1 | 0 |
| dcb081bb5e1dac41000e96fc37c8c322 | Pulmonary fibrosis | 0 | 0.010768 | 0.027495 | 0.012684 | 0.016982 | 0.018974 | 0 | 1 |

## 4. Sample Predictions for First 6 Sorted Ascending `image_id`s in Subset A

### Image `000d68e42b71d3eac10ccc077aba07c1` (Subset A sorted ascending)

| image_id | target | label | p_densenet | p_swin | p_effnet | ens_prob | threshold | pred | correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 000d68e42b71d3eac10ccc077aba07c1 | Atelectasis | 0 | 0.092958 | 0.093517 | 0.048207 | 0.078227 | 0.097140 | 0 | 1 |
| 000d68e42b71d3eac10ccc077aba07c1 | Cardiomegaly | 0 | 0.013822 | 0.017447 | 0.012204 | 0.014491 | 0.018560 | 0 | 1 |
| 000d68e42b71d3eac10ccc077aba07c1 | Consolidation | 0 | 0.026167 | 0.021889 | 0.021713 | 0.023256 | 0.040447 | 0 | 1 |
| 000d68e42b71d3eac10ccc077aba07c1 | Infiltration | 0 | 0.075625 | 0.054314 | 0.042308 | 0.057416 | 0.129361 | 0 | 1 |
| 000d68e42b71d3eac10ccc077aba07c1 | Nodule/Mass | 0 | 0.042741 | 0.032265 | 0.064742 | 0.046583 | 0.040037 | 1 | 0 |
| 000d68e42b71d3eac10ccc077aba07c1 | Pleural effusion | 0 | 0.067702 | 0.027103 | 0.034655 | 0.043153 | 0.074871 | 0 | 1 |
| 000d68e42b71d3eac10ccc077aba07c1 | Pleural thickening | 0 | 0.023404 | 0.027759 | 0.065485 | 0.038883 | 0.027031 | 1 | 0 |
| 000d68e42b71d3eac10ccc077aba07c1 | Pneumothorax | 0 | 0.435066 | 0.270931 | 0.420064 | 0.375354 | 0.023629 | 1 | 0 |
| 000d68e42b71d3eac10ccc077aba07c1 | Pulmonary fibrosis | 0 | 0.019971 | 0.025588 | 0.030869 | 0.025476 | 0.018974 | 1 | 0 |

### Image `003cfe5ce5c0ec5163138eb3b740e328` (Subset A sorted ascending)

| image_id | target | label | p_densenet | p_swin | p_effnet | ens_prob | threshold | pred | correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 003cfe5ce5c0ec5163138eb3b740e328 | Atelectasis | 0 | 0.009085 | 0.012305 | 0.022026 | 0.014472 | 0.097140 | 0 | 1 |
| 003cfe5ce5c0ec5163138eb3b740e328 | Cardiomegaly | 0 | 0.009892 | 0.012918 | 0.008597 | 0.010469 | 0.018560 | 0 | 1 |
| 003cfe5ce5c0ec5163138eb3b740e328 | Consolidation | 0 | 0.026844 | 0.015799 | 0.048770 | 0.030471 | 0.040447 | 0 | 1 |
| 003cfe5ce5c0ec5163138eb3b740e328 | Infiltration | 0 | 0.067252 | 0.039568 | 0.078587 | 0.061802 | 0.129361 | 0 | 1 |
| 003cfe5ce5c0ec5163138eb3b740e328 | Nodule/Mass | 0 | 0.043728 | 0.020809 | 0.057999 | 0.040845 | 0.040037 | 1 | 0 |
| 003cfe5ce5c0ec5163138eb3b740e328 | Pleural effusion | 0 | 0.010128 | 0.008708 | 0.014445 | 0.011093 | 0.074871 | 0 | 1 |
| 003cfe5ce5c0ec5163138eb3b740e328 | Pleural thickening | 0 | 0.015435 | 0.013236 | 0.021765 | 0.016812 | 0.027031 | 0 | 1 |
| 003cfe5ce5c0ec5163138eb3b740e328 | Pneumothorax | 0 | 0.024405 | 0.018489 | 0.020018 | 0.020971 | 0.023629 | 0 | 1 |
| 003cfe5ce5c0ec5163138eb3b740e328 | Pulmonary fibrosis | 0 | 0.014727 | 0.015384 | 0.019266 | 0.016459 | 0.018974 | 0 | 1 |

### Image `004dc2a50591fb5f1aaf012bffa95fd9` (Subset A sorted ascending)

| image_id | target | label | p_densenet | p_swin | p_effnet | ens_prob | threshold | pred | correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 004dc2a50591fb5f1aaf012bffa95fd9 | Atelectasis | 0 | 0.012259 | 0.012486 | 0.010457 | 0.011734 | 0.097140 | 0 | 1 |
| 004dc2a50591fb5f1aaf012bffa95fd9 | Cardiomegaly | 0 | 0.014352 | 0.007745 | 0.007861 | 0.009986 | 0.018560 | 0 | 1 |
| 004dc2a50591fb5f1aaf012bffa95fd9 | Consolidation | 0 | 0.019832 | 0.017363 | 0.045061 | 0.027418 | 0.040447 | 0 | 1 |
| 004dc2a50591fb5f1aaf012bffa95fd9 | Infiltration | 0 | 0.081401 | 0.083031 | 0.074701 | 0.079711 | 0.129361 | 0 | 1 |
| 004dc2a50591fb5f1aaf012bffa95fd9 | Nodule/Mass | 0 | 0.021977 | 0.036769 | 0.037191 | 0.031979 | 0.040037 | 0 | 1 |
| 004dc2a50591fb5f1aaf012bffa95fd9 | Pleural effusion | 0 | 0.012317 | 0.012824 | 0.005105 | 0.010082 | 0.074871 | 0 | 1 |
| 004dc2a50591fb5f1aaf012bffa95fd9 | Pleural thickening | 0 | 0.031131 | 0.025466 | 0.050380 | 0.035659 | 0.027031 | 1 | 0 |
| 004dc2a50591fb5f1aaf012bffa95fd9 | Pneumothorax | 0 | 0.011476 | 0.009143 | 0.011601 | 0.010740 | 0.023629 | 0 | 1 |
| 004dc2a50591fb5f1aaf012bffa95fd9 | Pulmonary fibrosis | 0 | 0.033983 | 0.034816 | 0.046015 | 0.038272 | 0.018974 | 1 | 0 |

### Image `00575e3846ebd05a909d97ba59c53d30` (Subset A sorted ascending)

| image_id | target | label | p_densenet | p_swin | p_effnet | ens_prob | threshold | pred | correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 00575e3846ebd05a909d97ba59c53d30 | Atelectasis | 0 | 0.017850 | 0.039382 | 0.069636 | 0.042289 | 0.097140 | 0 | 1 |
| 00575e3846ebd05a909d97ba59c53d30 | Cardiomegaly | 0 | 0.011369 | 0.012731 | 0.013278 | 0.012459 | 0.018560 | 0 | 1 |
| 00575e3846ebd05a909d97ba59c53d30 | Consolidation | 0 | 0.025389 | 0.014304 | 0.019733 | 0.019809 | 0.040447 | 0 | 1 |
| 00575e3846ebd05a909d97ba59c53d30 | Infiltration | 0 | 0.106648 | 0.090232 | 0.109291 | 0.102057 | 0.129361 | 0 | 1 |
| 00575e3846ebd05a909d97ba59c53d30 | Nodule/Mass | 0 | 0.022653 | 0.025162 | 0.022993 | 0.023603 | 0.040037 | 0 | 1 |
| 00575e3846ebd05a909d97ba59c53d30 | Pleural effusion | 0 | 0.020206 | 0.015421 | 0.018991 | 0.018206 | 0.074871 | 0 | 1 |
| 00575e3846ebd05a909d97ba59c53d30 | Pleural thickening | 0 | 0.013280 | 0.017405 | 0.011490 | 0.014058 | 0.027031 | 0 | 1 |
| 00575e3846ebd05a909d97ba59c53d30 | Pneumothorax | 0 | 0.014693 | 0.010128 | 0.012899 | 0.012574 | 0.023629 | 0 | 1 |
| 00575e3846ebd05a909d97ba59c53d30 | Pulmonary fibrosis | 0 | 0.017601 | 0.016344 | 0.009703 | 0.014549 | 0.018974 | 0 | 1 |

### Image `0061cf6d35e253b6e7f03940592cc35e` (Subset A sorted ascending)

| image_id | target | label | p_densenet | p_swin | p_effnet | ens_prob | threshold | pred | correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0061cf6d35e253b6e7f03940592cc35e | Atelectasis | 0 | 0.022548 | 0.281259 | 0.213376 | 0.172394 | 0.097140 | 1 | 0 |
| 0061cf6d35e253b6e7f03940592cc35e | Cardiomegaly | 0 | 0.010642 | 0.011412 | 0.015941 | 0.012665 | 0.018560 | 0 | 1 |
| 0061cf6d35e253b6e7f03940592cc35e | Consolidation | 0 | 0.015219 | 0.017237 | 0.021869 | 0.018109 | 0.040447 | 0 | 1 |
| 0061cf6d35e253b6e7f03940592cc35e | Infiltration | 0 | 0.140117 | 0.103565 | 0.074196 | 0.105959 | 0.129361 | 0 | 1 |
| 0061cf6d35e253b6e7f03940592cc35e | Nodule/Mass | 0 | 0.037514 | 0.029894 | 0.037278 | 0.034896 | 0.040037 | 0 | 1 |
| 0061cf6d35e253b6e7f03940592cc35e | Pleural effusion | 0 | 0.018750 | 0.016503 | 0.045061 | 0.026771 | 0.074871 | 0 | 1 |
| 0061cf6d35e253b6e7f03940592cc35e | Pleural thickening | 0 | 0.011667 | 0.024448 | 0.024638 | 0.020251 | 0.027031 | 0 | 1 |
| 0061cf6d35e253b6e7f03940592cc35e | Pneumothorax | 0 | 0.008790 | 0.029259 | 0.013601 | 0.017217 | 0.023629 | 0 | 1 |
| 0061cf6d35e253b6e7f03940592cc35e | Pulmonary fibrosis | 0 | 0.017725 | 0.025162 | 0.030219 | 0.024369 | 0.018974 | 1 | 0 |

### Image `006501b11e04aec2d403177b9ae0f34c` (Subset A sorted ascending)

| image_id | target | label | p_densenet | p_swin | p_effnet | ens_prob | threshold | pred | correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 006501b11e04aec2d403177b9ae0f34c | Atelectasis | 0 | 0.012492 | 0.008708 | 0.019452 | 0.013550 | 0.097140 | 0 | 1 |
| 006501b11e04aec2d403177b9ae0f34c | Cardiomegaly | 0 | 0.006971 | 0.011219 | 0.008744 | 0.008978 | 0.018560 | 0 | 1 |
| 006501b11e04aec2d403177b9ae0f34c | Consolidation | 0 | 0.017478 | 0.016463 | 0.024579 | 0.019507 | 0.040447 | 0 | 1 |
| 006501b11e04aec2d403177b9ae0f34c | Infiltration | 0 | 0.087006 | 0.111473 | 0.094881 | 0.097787 | 0.129361 | 0 | 1 |
| 006501b11e04aec2d403177b9ae0f34c | Nodule/Mass | 0 | 0.015113 | 0.016503 | 0.030724 | 0.020780 | 0.040037 | 0 | 1 |
| 006501b11e04aec2d403177b9ae0f34c | Pleural effusion | 0 | 0.009172 | 0.014166 | 0.015048 | 0.012795 | 0.074871 | 0 | 1 |
| 006501b11e04aec2d403177b9ae0f34c | Pleural thickening | 0 | 0.012580 | 0.014514 | 0.018146 | 0.015080 | 0.027031 | 0 | 1 |
| 006501b11e04aec2d403177b9ae0f34c | Pneumothorax | 0 | 0.018316 | 0.021679 | 0.011028 | 0.017008 | 0.023629 | 0 | 1 |
| 006501b11e04aec2d403177b9ae0f34c | Pulmonary fibrosis | 0 | 0.016445 | 0.014374 | 0.014445 | 0.015088 | 0.018974 | 0 | 1 |

## 5. Saved CSV Export

- Combined tabular CSV (`108` rows): `E:\mdpux\project60-xai-cxr\export\sample_predictions.csv`
