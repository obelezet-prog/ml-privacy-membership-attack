# ML Privacy: Membership Inference Attack on Clinical Data

A proof-of-concept demonstrating the privacy risks of Machine Learning models trained on sensitive medical data. This project highlights the intersection of **predictive ML for clinical diagnostics** and **data protection**.

## 🎯 Research Objective
When Machine Learning models are trained on medical datasets (e.g., for biomarker discovery), they can inadvertently memorize the training data. This project implements a **Membership Inference Attack** to determine if a specific patient's record was used to train the model, which is a severe violation of medical data privacy.
## 🛠️ Methodology
- **Dataset:** The publicly available Scikit-Learn Breast Cancer dataset (used as a proxy for clinical data).
- **Model:** Random Forest Classifier (a common algorithm for biomarker discovery).
- **The Attack:** ML models often output a "confidence score" (probability). Because models overfit the training data, they tend to be much more confident on patients they have seen before compared to unseen patients. The attacker sets a confidence threshold to infer membership.

## 📊 Results
- The model achieved high accuracy on the test set, proving its utility for diagnosis.
- **Vulnerability:** The model was significantly more confident on the training data.
- By setting a confidence threshold of 90%, the attacker successfully identified hundreds of records belonging to the training set.

## 🛡️ Mitigation Strategies
To protect patient privacy in ML, the following methods should be applied:
1.  **Differential Privacy:** Add mathematical noise to the training process so the model learns general patterns without memorizing individuals.
2.  **Output Perturbation:** Limit the granularity of the model's output probabilities so attackers cannot use confidence scores.
3.  **Regularization:** Use techniques to prevent overfitting (e.g., Dropout, L2 regularization).

## 🚀 How to Run
1. Clone this repository.
2. Install the required libraries:
   ```bash
   pip install scikit-learn numpy