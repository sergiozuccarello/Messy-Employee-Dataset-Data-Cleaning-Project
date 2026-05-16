# Advanced Data Cleaning & Preprocessing Pipeline

## 📖 Project Overview

This project was originally inspired by the [Clean a CSV Dataset](https://roadmap.sh/projects/clean-csv) challenge on roadmap.sh. 

The original scope of the challenge was to perform fundamental data cleaning tasks on a messy synthetic employee dataset, such as:
* Loading and inspecting the dataset.
* Handling basic encoding and delimiter issues.
* Fixing column data types and converting dates.
* Standardizing categorical columns.
* Exporting a clean CSV.

### Going Beyond the Basics: My 6-Step custom Pipeline

While the original requirements are a great starting point, I wanted to push myself further and experiment with more advanced Data Science and Machine Learning preprocessing techniques. Rather than relying on simple `.dropna()` methods or basic string formatting, I revamped the project goals to build a robust, ML-ready pipeline. 

My experimental approach is divided into these **6 comprehensive phases**:

1. **Data Loading & EDA:** Handling secure ingestion, delimiters, and identifying hidden structural anomalies.
2. **Structural Corrections:** Enforcing strict data types and safely securing the Primary Key by manipulating the DataFrame's index.
3. **Regex Standardization & Feature Extraction:** Using Regular Expressions to rescue corrupted data (e.g., negative phone numbers) and splitting concatenated strings into highly usable categorical features.
4. **Temporal Formatting:** Safely coercing string dates into native Pandas datetime objects for future time-series analysis.
5. **Advanced Imputation (KNN):** The core experiment of this project. Instead of simply dropping missing `Age` and `Salary` data, I implemented a Multivariate K-Nearest Neighbors (KNN) imputation strategy via `scikit-learn` to predict and fill nulls based on multidimensional feature similarities.
6. **Final Audit & Export:** Reconstructing the dataset, verifying absolute structural integrity (zero nulls), and exporting a flawless dataset ready for predictive modeling.

If you want to know more, below is the exhaustive documentation of my thought process and the code implementation for each phase.

---

### `Q1 - Load the dataset and inspect it before doing anything + handling encoding and delimiter issues at load time`

Before applying any transformations or machine learning algorithms, the absolute first step is to load the dataset and perform a comprehensive exploratory inspection.

Below is the step-by-step breakdown of the initial data ingestion and diagnostic checks.

### Step 1: Secure Data Loading
I started by importing the standard data manipulation libraries: `pandas` for DataFrame operations and `numpy` for numerical computations.
* **Loading the CSV:** I used `pd.read_csv()` with explicit parameter declarations:
    * `encoding="utf-8"`: This ensures that any special characters or international symbols in text columns (like names or regions) are parsed correctly without throwing decoding errors.
    * `sep=","`: While commas are the default, explicitly defining the delimiter prevents runtime failures if the dataset was accidentally saved as a semicolon-separated file or TSV.

### Step 2: High-Level Structural Review
To get an immediate sense of the dataset's architecture, I used `df.head()` and `df.info()`. The dataset consists of **1020 entries (rows)** and **12 columns**.

The `Department_Region` column appears to be a concatenated feature (e.g., "DevOps-California"). This will require splitting later to isolate the independent impacts of Department and Region. Furthermore, there are clearly visible `NaN` values right from the start in the `Age` column.

* **Data Types (`df.info()`):** Most columns are correctly inferred as strings (`object`), but `Age` and `Salary` are `float64` (which is correct to accommodate missing values), `Remote_Work` is parsed perfectly as `bool`, and `Phone` is inferred as `int64`. 

### Step 3: Data Integrity and Cardinality Analysis
A crucial part of EDA is verifying if the data makes logical sense in the context of the real world. I ran a series of checks using `df.duplicated()` and `df.nunique()`.

`df.duplicated().sum()` returned `0`. This is great - there are no perfectly identical, redundant rows in the dataset.

Analyzing the number of unique entries per column tells us exactly how to handle them:

`Employee_ID` (1020 unique): this confirms every row is a distinct employee, making it ideal to be set as the DataFrame index later.

`First_Name` / `Last_Name` (8 unique): this highly restricted pool of names strongly confirms the synthetic nature of the dataset. I will treat them as standard strings but exclude them from predictive modeling.

`Email` (84 unique): With 1020 employees but only 84 unique emails, it is clear that many employees share the same placeholder email address. This renders the `Email` column completely useless for unique identification or analysis, flagging it as a prime candidate for deletion.

`Department_Region` (36 unique): This is an unusually high number for basic departments/regions. It strongly suggests the presence of spelling variations, typos or messy concatenation. This column will require deep cleaning.

`Status`, `Performance_Score`, `Remote_Work`: Have very low unique counts (2-4), confirming they are perfectly suited for categorical/ordinal encoding.

### Step 4: Statistical Anomalies and The "Pandas Type Inference Trap"
Running `df.describe(include="all")` provides summary statistics for both numerical and categorical data. While most metrics looked normal, an immediate red flag appeared in the `Phone` column, which showed negative mean values and a minimum value of `-9.99e+09`, and phone numbers cannot be negative.

This confirms that Pandas incorrectly inferred the data type. The raw text likely contains characters that Pandas couldn't interpret properly (like hyphens, parentheses, or country codes), causing a misinterpretation during the read phase. This column must be explicitly forced into a string (`object`) type and completely cleaned of non-numeric characters to be usable.

### Step 5: Defining the Missing Values Baseline
Finally, I ran `df.isnull().sum()` to quantify the exact volume of missing data.
* `Age`: **211 nulls** (~20% of the dataset).
* `Salary`: **24 nulls** (~2% of the dataset). 

---

### `Q2 - Fixing column data types explicitly using the dtype argument`

This phase focuses on defining the dataset's primary key and correcting the most critical data type parsing error identified during the initial inspection.

### Step 1: Establishing the Primary Index (`set_index`)
In tabular data analysis and machine learning, it is crucial to separate row identifiers from the actual features that will be analyzed or fed into algorithms. 

* **Action:** I executed `df.set_index("Employee_ID", inplace=True)` to elevate the `Employee_ID` column from a standard feature column to the DataFrame's official index.
By setting it as the index, we safely "hide" it from future numerical operations. If left as a standard column, algorithms might later attempt to calculate meaningless metrics on it (like the variance of ID strings).

### Step 2: Rescuing the Corrupted Phone Numbers (`astype`)
As flagged during the `df.describe()` check, Pandas aggressively inferred the `Phone` column as a numerical type (`int64`). Because raw phone numbers often contain non-numeric characters (like hyphens, parentheses, or a leading `+`), Pandas misinterpreted them, resulting in massive, corrupted negative numbers.

it makes no logical sense to calculate an "average" or "maximum" phone number. By forcing the data type to `str` (Object), we halt the numerical misinterpretation and force Pandas to treat the data as raw text.

It is important to note that in this step, I am only correcting the schema type. The resulting strings will now be human-readable but will still contain all the messy, non-digit characters. I am intentionally deferring the actual string manipulation (stripping out parentheses, dashes, etc.) to a dedicated standardization phase.

---
### `Q3 - Value standardization and data consistency`

This phase targets the standardization of string variables and the extraction of usable machine-learning features from concatenated text.

### Step 1: Deep Regex Cleaning (The `Phone` Column)
Phone numbers are still corrupted, containing a chaotic mix of scientific notation characters (like 'e' or '.'), dashes, and parentheses. 

I applied a Regular Expression (Regex) replacement across the entire series: the regex pattern `\D` is a powerful meta-character that matches *any non-digit character*. By replacing every match with an empty string `""`, I systematically stripped away every dash, decimal point, parenthesis, and letter.

This guarantees consistency and prevents any matching or formatting errors if this data were to be exported to a CRM or database.

### Step 2: Feature Extraction (Splitting `Department_Region`)
During the initial EDA, `df.nunique()` flagged the `Department_Region` column for having an abnormally high cardinality (36 unique values).

Upon closer inspection, the values were neatly structured as concatenated strings (e.g., "DevOps-California"). Therefore, I split the column into two distinct variables  

The `expand=True` argument is a crucial Pandas parameter - instead of returning a list of strings inside a single column, it instantly expands the split items into separate, fully-fledged DataFrame columns.

I then assigned these new columns to `["Department", "Region"]` and immediately dropped the original `Department_Region` column (`axis=1, inplace=True`). Dropping the parent column is mandatory to prevent redundant data and potential multicollinearity in future modeling.

### Step 3: Verification and Dimensionality Reduction
To validate the success of the feature extraction, I ran a final `df.nunique()` check.

If the original `Department_Region` had 36 unique values, the newly extracted `Department` column has exactly **6 unique values**, and the `Region` column also has exactly **6 unique values**.

Finally, this is a massive victory for data standardization. We have successfully collapsed a messy, high-cardinality column into two clean, low-cardinality categorical features. Because the values within these columns (e.g., 'Finance', 'Admin', 'Texas', 'Nevada') are already standardized, they require no further string mapping and are perfectly primed for ordinal or One-Hot encoding in the upcoming Machine Learning pipeline.

---

### `Q4 - Convert date columns using pd.to_datetime() with errors='coerce'`

The final step before advancing to complex imputation or analysis is ensuring that time-based data is machine-readable. Dates imported from CSVs are inherently treated as raw text strings (`object`), which renders calculating employee tenure or tracking turnover rates impossible.

### Step 1: Safe Datetime Conversion
To unlock time-series capabilities, I transformed the `Join_Date` column into a native Pandas datetime object.

The `errors="coerce"` was a safety net: real-world data often contains unparseable date strings (e.g., "TBD", "N/A", or corrupted text). By setting the errors parameter to `coerce`, Pandas safely bypasses these errors, converting invalid entries into `NaT` (Not a Time) instead of crashing the entire script.

### Step 2: Final State Verification
With the formatting complete, I ran `df.head()` and `df.isnull().sum()` to audit the dataset's final state before modeling.

The output confirms that `Employee_ID` is correctly locked as the index, `Phone` numbers are clean strings, and the categorical features (`Department` and `Region`) are cleanly separated. Moreover, the null check confirms that our structural cleaning didn't inadvertently destroy data. The only missing values remaining are the originally identified 211 in `Age` and 24 in `Salary`.

The dataset is now structurally pristine and uniformly formatted. It is fully prepared for the advanced multi-variate KNN imputation strategy designed in Phase 1 to resolve the remaining `Age` and `Salary` nulls.

---

### `Q5 - Handling missing values: a Multivariate KNN Imputation Strategy`

With the foundational architecture secured, string anomalies resolved, and temporal features successfully formatted, the dataset is finally structurally sound. However, we must now confront the final and most complex hurdle identified during our initial EDA: the missing data.

Since `df.info()` provided a very small number of nulls for the `Salary` column (24), the standard and quickest solution would be to simply drop these rows. Nevertheless, dropping data can always lead to information loss. Instead, I decided to implement a more robust statistical reasoning to impute these nulls. 

Salary is rarely a random variable; it is heavily dependent on other employee characteristics such as their `Department`, `Region`, `Age`, `Performance_Score`, and seniority. 

For this reason, I decided to implement a **K-Nearest Neighbors (KNN)** strategy using `sklearn` to find the closest employee profiles in the multidimensional space and determine the missing salaries (and ages) with the highest possible accuracy.

### Step 1: Feature Engineering
To calculate employees' seniority - a crucial driver in salary determination - I transformed the `Join_Date` into a continuous numerical variable called `Tenure_Days` by subtracting the employee's join date from the most recent date in the dataset.

### Step 2: Categorical Encoding
To allow the KNN algorithm to calculate Euclidean distances, all text-based categorical variables had to be converted into a numerical format:

- `Performance_Score`: after cleaning the text data (stripping hidden whitespaces and standardizing capitalization to prevent mapping errors), I mapped the values to increasing integers (Poor = 1, Average = 2, Good = 3, Excellent = 4). This preserves the weighted importance of performance.

- `Remote_Work` was mapped to standard `0` and `1`.

- `Department`, `Region`, and `Status` lack a natural hierarchy. I applied `One-Hot Encoding` (`pd.get_dummies`) and to avoid the Dummy Variable Trap (multicollinearity), I used `drop_first=True`.

### Step 3: Feature Scaling (A critical step)
After encoding, our dataset contained binary features (0 or 1), ordinal features (1 to 4), ages (e.g., 20 to 65), and tenure days (ranging in the thousands). Without scaling, the algorithm would assume that a difference of 1000 days in tenure is mathematically "further apart" than working in two completely different continents (which is only a difference of 1 in one-hot encoding).

Therefore, I applied a `MinMaxScaler` to compress all features into a strictly `[0, 1]` range. Moreover, because `sklearn` outputs raw NumPy arrays, it strips away the DataFrame's index - to prevent data misalignment, I explicitly reconstructed the Pandas DataFrame after scaling, explicitly re-attaching the `Employee_ID` index.

### Step 4: KNN Imputation using NaN-Euclidean Distance
With the data perfectly scaled and encoded, I ran the `KNNImputer` using 5 neighbors.

`How does it work?` For every row with a missing `Salary` or `Age`, the imputer looks at all other variables (Tenure, Department, Performance, etc.) and calculates the *NaN-Euclidean distance* to find the 5 employees with the most mathematically similar profiles. The algorithm then takes the average `Salary` and `Age` of those 5 closest neighbors and uses it to fill the missing values in our target row.

### Step 5: Reverse Scaling and Data Reconstruction
The output of the `KNNImputer` is highly accurate, but the values are still compressed in the `[0, 1]` scale (e.g., an imputed salary might look like `0.785`).
For this reasion I applied `scaler.inverse_transform()` to revert the entire matrix back to its real-world scales (e.g., transforming `0.785` back into `$85,000`). 

Finally, I isolated the fully imputed and correctly scaled `Age` and `Salary` columns. Relying on the `Employee_ID` index that was meticulously preserved throughout the pipeline, I safely injected these clean columns back into the original, unaltered DataFrame. Missing values were solved without losing a single row or distorting the original data types.

---
### ` Q6 - Export a cleaned version of the dataset and do a final audit`

After reconstructing the original DataFrame with our newly imputed values, a final `df.isnull().sum()` check confirmed the ultimate success of this pipeline: the dataset now contains **zero missing values**. 

By opting for a multivariate KNN strategy instead of a lazy dropping approach, we successfully salvaged ~20% of our dataset's `Age` data and plugged the `Salary` gaps without distorting the underlying statistical distributions. We achieved a fully populated dataset while retaining all 1,020 original employee records.

As a final, critical step, the pristine dataset was exported to a new file (`Messy_Employee_dataset_CLEANED.csv`). During the export, the `index=True` parameter was explicitly called to ensure that our primary key (`Employee_ID`) was preserved in the final file. 

The dataset has successfully transitioned from a messy, unformatted, and incomplete CSV into a robust, high-fidelity asset that is 100% ready for advanced analytics, BI dashboards, or predictive machine learning models.
