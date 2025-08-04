# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from io import StringIO

# Create sample unemployment data (replace with your own CSV if needed)
data = StringIO("""
Date,Unemployment Rate
2019-01-01,3.9
2019-02-01,3.8
2019-03-01,3.8
2019-04-01,3.6
2019-05-01,3.6
2019-06-01,3.7
2019-07-01,3.7
2019-08-01,3.7
2019-09-01,3.5
2019-10-01,3.6
2019-11-01,3.5
2019-12-01,3.5
2020-01-01,3.6
2020-02-01,3.5
2020-03-01,4.4
2020-04-01,14.7
2020-05-01,13.3
2020-06-01,11.1
2020-07-01,10.2
2020-08-01,8.4
2020-09-01,7.9
2020-10-01,6.9
2020-11-01,6.7
2020-12-01,6.7
2021-01-01,6.3
2021-02-01,6.2
2021-03-01,6.0
""")

# Load data
df = pd.read_csv(data)
df['Date'] = pd.to_datetime(df['Date'])

# Preview
print("🔍 First 5 rows of data:")
print(df.head())

# =========================
# 📊 Trend Visualization
# =========================
plt.figure(figsize=(12, 6))
sns.lineplot(x='Date', y='Unemployment Rate', data=df, marker='o')
plt.title("Unemployment Rate Over Time")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# =========================
# 🦠 COVID-19 Impact
# =========================
covid_df = df[df['Date'] >= '2020-01-01']

plt.figure(figsize=(12, 6))
sns.lineplot(data=covid_df, x='Date', y='Unemployment Rate', color='red', marker='o')
plt.title('Unemployment Rate During COVID-19 (2020 Onwards)')
plt.xlabel('Date')
plt.ylabel('Unemployment Rate (%)')
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# =========================
# 📅 Seasonality Analysis
# =========================
df['Month'] = df['Date'].dt.month_name()

monthly_avg = df.groupby('Month')['Unemployment Rate'].mean().reindex([
    'January', 'February', 'March', 'April', 'May', 'June',
    'July', 'August', 'September', 'October', 'November', 'December'
])

plt.figure(figsize=(12, 6))
sns.barplot(x=monthly_avg.index, y=monthly_avg.values, palette='coolwarm')
plt.title('Average Unemployment Rate by Month')
plt.xlabel('Month')
plt.ylabel('Unemployment Rate (%)')
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.show()

# =========================
# 📌 Key Insights
# =========================
# Highest & lowest unemployment
max_row = df[df['Unemployment Rate'] == df['Unemployment Rate'].max()]
min_row = df[df['Unemployment Rate'] == df['Unemployment Rate'].min()]

print("\n🔺 Highest Unemployment Rate:")
print(max_row[['Date', 'Unemployment Rate']])

print("\n🔻 Lowest Unemployment Rate:")
print(min_row[['Date', 'Unemployment Rate']])

# =========================
# 💡 Policy Suggestion Summary
# =========================
print("\n📌 Insight:")
print("""
• The unemployment rate spiked in April 2020 due to COVID-19 lockdowns, reaching 14.7%.
• Post-COVID recovery shows gradual decline in unemployment through 2021.
• Seasonal patterns show slight rise in early/mid-year months.
• Policies during crises should focus on income support, job retention, and emergency employment programs.
""")