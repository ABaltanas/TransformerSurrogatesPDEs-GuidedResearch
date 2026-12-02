# Surrogate Benchmark Evaluation Report

**Checkpoint:** `models/uPDEt/lion_bs16_vs_bs1_study/batch_size_16_epochs_200_lr_7e-5/best_model.pt`

---

### 1. Physical Accuracy Metrics (Real Physical Units: mm)
| Metric | Value | Reference Standard | Assessment |
| :--- | :--- | :--- | :--- |
| **Pure Displacement Relative L2 Error** | **8.74%** | < 5.0% | Adequate |
| **Joint 4-Channel Relative L2 Error (Literature)** | **0.15%** | < 1.0% | Excellent |
| **Surface Contact L2 Error** | **7.36%** | < 6.0% | Moderate |
| **Volume Interior L2 Error** | **9.12%** | < 5.0% | Moderate |
| **Maximum Pointwise Error (L_inf)** | **0.653 mm** | Peak displacement: ~6.5 mm | Peak localized deviation |
| **Sobolev H1 Semi-Norm Error** | **17.28%** | < 10.0% | Strain gradient fidelity |

---

### 2. Solid Mechanics Feasibility (Die Non-Penetration Constraint)
| Metric | Value | Constraint Threshold | Status |
| :--- | :--- | :--- | :--- |
| **Max Die Penetration Depth** | **0.0000 mm** | < 0.05 mm | **PASS** |
| **Mean Die Penetration** | **0.0000 mm** | < 0.01 mm | **PASS** |
| **Contact Violation Rate** | **0.0%** of boundary nodes | < 5.0% | **PASS** |

---

### 3. Computational Performance vs. Numerical Solver (ABAQUS FEM)
| Hardware / Execution Metric | Evaluated Value |
| :--- | :--- |
| **Inference Latency per Sample** | **1.68 ms** |
| **Peak GPU VRAM Allocation** | **101.3 MB** |
| **Trainable Parameters** | **1,197,074** |
| **Abaqus FEM Solver Runtime** | ~120.0 seconds / simulation |
| **Surrogate Speedup Factor** | **71,377x Faster** |

---

### 4. Training Convergence & Optimization KPIs
| Training Metric / KPI | Value | Reference / Status |
| :--- | :--- | :--- |
| **Total Completed Epochs** | **200** | Full training schedule executed |
| **Optimal Checkpoint Epoch** | **Epoch 199** | Lowest validation error checkpoint |
| **Initial Total Loss (Epoch 1)** | **1.0243e+00** (Train: 1.1492e+00) | Optimization starting point |
| **Optimal Validation Loss** | **3.7749e-02** | **96.3% Total Reduction** |
| **Final Epoch Total Loss** | Train: **3.2522e-02** | Val: **3.8890e-02** | Terminal training state |
| **Surface Contact Loss (Best)** | Train: **5.8675e-03** | Val: **6.2623e-03** | Boundary contact adherence |
| **Volume Interior Loss (Best)** | Train: **2.6772e-02** | Val: **3.1486e-02** | Continuum deformation fidelity |
| **Generalization Gap (Val - Train)** | **+5.1091e-03** | Generalization error spread |
| **Learning Rate Transition** | **1.01e-05 -> 1.00e-06** | Scheduled annealing |
| **Convergence Assessment** | **Strong Convergence (96.3% Error Drop, Peak at Epoch 199)** | Solid mechanics surrogate stability |

---

### 5. Benchmark Visualizations

#### A. Training Convergence Curves & Error per Epoch
![Training Convergence Curves](training_curves.png)

#### B. Deformed Mesh & Physical Displacement Verification Contours
![Surrogate Verification Contours](evaluation_contours.png)

#### C. Spatiotemporal Trajectory Evolution & Surrogate Accuracy
![evaluation_trajectory_sample00](evaluation_trajectory_sample00.png)

![evaluation_trajectory_sim907_sample00](evaluation_trajectory_sim907_sample00.png)

![evaluation_trajectory_sim908_sample01](evaluation_trajectory_sim908_sample01.png)

![evaluation_trajectory_sim909_sample02](evaluation_trajectory_sim909_sample02.png)

![evaluation_trajectory_sim910_sample03](evaluation_trajectory_sim910_sample03.png)


#### D. Verification Gallery Across Time Steps and Test Samples
- [evaluation_contours_sample00_sim907_step10_t0.526.png](evaluation_contours_sample00_sim907_step10_t0.526.png)
- [evaluation_contours_sample00_sim907_step19_t1.000.png](evaluation_contours_sample00_sim907_step19_t1.000.png)
- [evaluation_contours_sample00_step00_t0.000.png](evaluation_contours_sample00_step00_t0.000.png)
- [evaluation_contours_sample00_step05_t0.263.png](evaluation_contours_sample00_step05_t0.263.png)
- [evaluation_contours_sample00_step10_t0.526.png](evaluation_contours_sample00_step10_t0.526.png)
- [evaluation_contours_sample00_step15_t0.789.png](evaluation_contours_sample00_step15_t0.789.png)
- [evaluation_contours_sample00_step19_t1.000.png](evaluation_contours_sample00_step19_t1.000.png)
- [evaluation_contours_sample01_sim908_step10_t0.526.png](evaluation_contours_sample01_sim908_step10_t0.526.png)
- [evaluation_contours_sample01_sim908_step19_t1.000.png](evaluation_contours_sample01_sim908_step19_t1.000.png)
- [evaluation_contours_sample02_sim909_step10_t0.526.png](evaluation_contours_sample02_sim909_step10_t0.526.png)
- [evaluation_contours_sample02_sim909_step19_t1.000.png](evaluation_contours_sample02_sim909_step19_t1.000.png)
- [evaluation_contours_sample03_sim910_step10_t0.526.png](evaluation_contours_sample03_sim910_step10_t0.526.png)
- [evaluation_contours_sample03_sim910_step19_t1.000.png](evaluation_contours_sample03_sim910_step19_t1.000.png)
