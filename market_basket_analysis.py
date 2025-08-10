import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv(r"C:\Users\User\Desktop\market-basket-analysis-proj\Online Retail.csv", encoding='ISO-8859-1')
df = df[['InvoiceNo', 'Description']]
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

# Create basket (transaction-product matrix)
basket = (df.groupby(['InvoiceNo', 'Description'])['Description']
            .count().unstack().reset_index().fillna(0)
            .set_index('InvoiceNo'))
basket = basket.map(lambda x: 1 if x > 0 else 0)

# Apply Apriori algorithm
frequent_itemsets = apriori(basket, min_support=0.02, use_colnames=True)
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)

# Show and plot top rules
top_rules = rules.sort_values('lift', ascending=False).head(10)
print(top_rules[['antecedents', 'consequents', 'lift', 'support', 'confidence']])

plt.barh(top_rules['consequents'].astype(str), top_rules['lift'])
plt.xlabel('Lift')
plt.ylabel('Product Combination')
plt.title('Top Product Associations')
plt.tight_layout()
plt.show()
