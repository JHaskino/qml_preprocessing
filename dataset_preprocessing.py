#!/usr/bin/env python
# coding: utf-8

# #### **Data Dictionary**
# ##### Estimation of Obesity Levels Based On Eating Habits and Physical Condition 
# 
# 1. **Gender**: Gender of the person
# 2. **Age**: Age of the person
# 3. **Height**: Height of the person
# 4. **Weight**: Weight of the person
# 5. **family_history_with_overweight**: Has a family member suffered or suffers from being overweight?
# 6. **FAVC**: Do you eat high caloric food frequently?
# 7. **FCVC**: Do you usually eat vegetables in your meals?
# 8. **NCP**: How many main meals do you have per day?
# 9. **CAEC**: Do you eat any food between meals?
# 10. **SMOKE**: Whether the person smokes
# 11. **CH2O**: Consumption of water
# 12. **SCC**: Do you monitor the calories you eat daily?
# 13. **FAF**: How often do you have physical activity?
# 14. **TUE**: How much time do you use technological devices such as cell phone, videogames, television, computer and others?
# 15. **CALC**: How often do you drink alcohol?
# 16. **MTRANS**: Which transportation do you usually use?
# 17. **NObeyesdad**: Obesity level
# 

# In[8]:


import polars as pl
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from rich import print

from preproessing import (
    transform_binary_columns,
    transform_categorical_columns,
    transform_transportation,
    transform_gender,
    round_and_cast_columns,
)
#from rich.traceback import install

#install()


# In[9]:


schema_overrides = { 
                    "Gender": pl.Categorical, 
                    "Age": pl.Float32, 
                    "Height": pl.Float32, 
                    "Weight": pl.Float32, 
                    "family_history_with_overweight": pl.Categorical, 
                    "FAVC": pl.Categorical, 
                    "FCVC": pl.Float32, 
                    "NCP": pl.Float32, 
                    "CAEC": pl.Categorical, 
                    "SMOKE": pl.Categorical, 
                    "CH2O": pl.Float32, 
                    "SCC": pl.Categorical, 
                    "FAF": pl.Float32, 
                    "TUE": pl.Float32, 
                    "CALC": pl.Categorical, 
                    "MTRANS": pl.Categorical, 
                    "NObeyesdad": pl.Categorical 
                    }


obesity_df = pl.read_csv("data/obesity_data.csv", schema_overrides=schema_overrides)

# Transform binary columns
binary_cols = ["family_history_with_overweight", "FAVC", "SMOKE", "SCC"]
obesity_df = transform_binary_columns(obesity_df, binary_cols)

# Transform categorical columns
categorical_mapping = {
    "CAEC": ["no", "Sometimes", "Frequently", "Always"],
    "CALC": ["no", "Sometimes", "Frequently", "Always"],
}
obesity_df = transform_categorical_columns(obesity_df, ["CAEC", "CALC"], categorical_mapping)

# Transform transportation column
obesity_df = transform_transportation(obesity_df)

# Transform gender column
obesity_df = transform_gender(obesity_df)

# Round and cast numerical columns
numeric_cols = ["Age", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
obesity_df = round_and_cast_columns(obesity_df, numeric_cols)

# Round and cast height column
obesity_df = round_and_cast_columns(obesity_df, ["Height"], dtype=pl.Float32)

# Inspect the final dataframe
print(obesity_df.head(20))


# In[10]:


print(obesity_df.describe())


# In[17]:


for col in obesity_df.columns:
    if obesity_df[col].dtype == pl.Float32:
        sns.histplot(obesity_df[col])
        plt.title(col)
        plt.show()

for col in obesity_df.columns:
    if obesity_df[col].dtype == pl.Int32:
        sns.histplot(obesity_df[col], bins=np.arange(min(obesity_df[col]) - 0.5, max(obesity_df[col]) + 1.5))
        plt.xticks(np.arange(min(obesity_df[col]), max(obesity_df[col]) + 1, 1))
        plt.title(col)
        plt.show()
        


# In[22]:


# Class distribution plot
class_order = ["Insufficient_Weight", "Normal_Weight", "Overweight_Level_I", "Overweight_Level_II", "Obesity_Type_I", "Obesity_Type_II", "Obesity_Type_III"]

sns.countplot(x=obesity_df["NObeyesdad"], order=class_order)
plt.title("Class Distribution")

# Rotate class names
plt.xticks(rotation=45)

# Show the plot
plt.show()


# In[ ]:





# In[ ]:





# In[ ]:




