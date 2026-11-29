# Customer-Churn-Prediction
Customer churn prediction using the IBM Telco dataset
 Customer Churn Prediction  Problem Statement Customer churn is a major challenge for subscription-based businesses such as telecom companies. Acquiring new customers is significantly more expensive than retaining existing ones. The goal of this project is to predict which customers are likely to churn so that businesses can take proactive retention actions and reduce revenue loss. This project focuses on: Identifying customers at high risk of churn Prioritizing recall to minimize missed churners Understanding the key drivers behind churn behavior
Dataset:

Source: Telco Customer Churn – IBM Dataset (Kaggle)
Size: 7,043 customers × 33 features
Target Variable:
Churn Value (binary)
1 → Customer churned
0 → Customer retained
The dataset contains customer demographics, service usage, billing information, and customer lifetime value (CLTV).

To prevent data leakage, the following columns were excluded from modeling:

Churn Label
Churn Score
Churn Reason
CustomerID
Key Feature Types Customer demographics: Gender, Senior Citizen, Dependents Account information: Tenure Months, Contract type, Payment Method Service usage: Internet Service, Online Security, Tech Support Billing: Monthly Charges, Total Charges, CLTV Data Handling Notes Removed data leakage columns (Churn Reason, Churn Score, Churn Label) Converted mixed-type numeric columns safely Handled missing values Dropped high-cardinality geographic identifiers 
🛠️ Approach
1️⃣ Data Preprocessing Dropped irrelevant and leakage-prone columns Encoded categorical variables using LabelEncoder Scaled numerical features using StandardScaler Preserved feature names after scaling for interpretability
2️⃣ Handling Class Imbalance The dataset is imbalanced (~26% churn) Used class_weight="balanced" to improve churn detection Stratified train-test split to maintain class distribution 
3️⃣ Models Trained Logistic Regression (baseline & final model) Random Forest Classifier (comparison model) 
4️⃣ Evaluation Strategy Focused on Recall for churn class (1) Accuracy was treated as secondary Used: Confusion Matrix Precision, Recall, F1-score 📈 Results (Recall-Focused) 🔹 Logistic Regression (Final Model) Recall (Churn = 1): ~0.78 Correctly identifies ~78% of customers who will churn Slightly lower accuracy, but far fewer missed churners 🔹 Random Forest Recall (Churn = 1): ~0.47 Higher overall accuracy Misses a large number of churners → not ideal for business use ✅ Final Model Choice:
Logistic Regression Reason: In churn prediction, missing churners is more costly than false alarms. 
🔍 Feature Importance (Key Churn Drivers) Top factors influencing churn: Total Charges Tenure Months Monthly Charges Contract Type Customer Lifetime Value (CLTV) Online Security Tech Support Dependents
💡 Business Insights Customers with shorter tenure are more likely to churn High monthly charges increase churn risk Month-to-month contracts show significantly higher churn Customers lacking online security or tech support are more likely to leave High-value customers (CLTV) require early retention strategies Actionable Recommendations Offer incentives to move customers to long-term contracts Target high-risk customers early with discounts or support upgrades Improve bundled services (security, support) for retention 🧠 Key Learnings Business-driven metrics (recall) matter more than raw accuracy Preventing data leakage is critical in real-world ML Simple, explainable models can outperform complex ones for decision-making Feature scaling improves convergence and stability 🧾 Tech Stack Python Pandas, NumPy Scikit-learn Logistic Regression, Random Forest StandardScaler
