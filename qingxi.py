import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 绘图设置，避免乱码
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据
df = pd.read_csv("hotel_bookings.csv")

# 1. 查看数据的行列数（样本量和字段数）
print("数据集形状：", df.shape)

# 2. 查看前5行数据，对数据有个直观印象
df.head()

# 3. 查看数据类型和缺失值情况
print("\n数据基本信息：")
print(df.info())

# 4. 查看每列的缺失值数量
print("\n各列缺失值统计：")
print(df.isnull().sum())

# 5. 查看数值型字段的统计描述（均值、标准差、最值等）
print("\n数值型字段统计描述：")
print(df.describe())

# 6. 强制显示所有列
pd.set_option('display.max_columns', None)
print(df.describe())

# --------------------------
# 数据清洗
# --------------------------

### 缺失值处理

# 1. children 字段：缺失值填充为 0（代表没有儿童）
df['children'] = df['children'].fillna(0)

# 2. country 字段：缺失值标记为 'Unknown'
df['country'] = df['country'].fillna('Unknown')

# 3. agent 字段：缺失值标记为 0（代表无代理预订）
df['agent'] = df['agent'].fillna(0)

# 4. company 字段：缺失值太多，直接删除
df = df.drop('company', axis=1)

# 验证：处理后所有缺失值的总数
print("处理后缺失值总数：", df.isnull().sum().sum())


### 异常值处理（按业务逻辑清洗）

# 1. 剔除 adr 为负数（无效房价）
df = df[df['adr'] > 0]

# 2. 剔除 adr 极端高价（超过 3 倍标准差）
df = df[df['adr'] < df['adr'].mean() + 3 * df['adr'].std()]

# 3. 剔除“没有成人，但有儿童/婴儿”的无效订单
df = df[~((df['adults'] == 0) & (df['children'] > 0))]
df = df[~((df['adults'] == 0) & (df['babies'] > 0))]

# 4. 剔除“入住 0 晚”的无效订单
total_stay = df['stays_in_week_nights'] + df['stays_in_weekend_nights']
df = df[total_stay > 0]

# 5. 剔除人数异常（超过 6 人，基本是错误录入）
df = df[df['adults'] <= 6]

# 6.输出清洗结果
print("异常值处理完成！")
print(f"清洗后数据量：{df.shape[0]} 行")
print("\n清洗后 adr 统计：")
print(df['adr'].describe())


###重复值处理

# 1. 检查是否有重复行
print("重复值数量：", df.duplicated().sum())

# 2. 如果有重复值，直接删除
df = df.drop_duplicates()
print(f"去重后数据量：{df.shape[0]}")


# --------------------------
# 探索性数据分析（EDA）
# --------------------------

# 计算整体取消率
cancel_rate = df['is_canceled'].mean() * 100
print(f"整体取消率：{cancel_rate:.2f}%")

# 绘制取消与未取消订单数量分布
plt.figure(figsize=(6, 4))
sns.countplot(x='is_canceled', data=df, hue='is_canceled', palette=['#2ecc71', '#e74c3c'], legend=False)
plt.title('预订取消情况分布')
plt.xlabel('是否取消（0=未取消，1=取消）')
plt.ylabel('订单数')
plt.show()

# 1. 酒店类型与取消率
hotel_cancel = df.groupby('hotel')['is_canceled'].mean() * 100
print("===== 1. 各酒店类型取消率 =====")
print(hotel_cancel.round(2))

plt.figure(figsize=(8, 5))
sns.barplot(x='hotel', y='is_canceled', data=df, hue='hotel', palette='viridis', legend=False)
plt.title('不同酒店类型的取消率对比')
plt.xlabel('酒店类型')
plt.ylabel('取消率 (%)')
plt.show()

# 2. 提前预订天数与取消率
df['lead_time_bin'] = pd.cut(
    df['lead_time'],
    bins=[0, 30, 90, 180, 365, 1000],
    labels=['0-30天', '31-90天', '91-180天', '181-365天', '365天以上']
)

lead_cancel = df.groupby('lead_time_bin', observed=True)['is_canceled'].mean() * 100
print("\n===== 2. 不同提前预订天数的取消率 =====")
print(lead_cancel.round(2))

plt.figure(figsize=(10, 5))
sns.barplot(x='lead_time_bin', y='is_canceled', data=df, hue='lead_time_bin', palette='coolwarm', legend=False)
plt.title('提前预订天数与取消率关系')
plt.xlabel('提前预订天数')
plt.ylabel('取消率 (%)')
plt.show()

# 3. 押金类型与取消率
deposit_cancel = df.groupby('deposit_type')['is_canceled'].mean() * 100
print("\n===== 3. 不同押金类型的取消率 =====")
print(deposit_cancel.round(2))

plt.figure(figsize=(8, 5))
sns.barplot(x='deposit_type', y='is_canceled', data=df, hue='deposit_type', palette='Set2', legend=False)
plt.title('押金类型与取消率关系')
plt.xlabel('押金类型')
plt.ylabel('取消率 (%)')
plt.show()

# 4. 入住月份与取消率
month_cancel = df.groupby('arrival_date_month', observed=True)['is_canceled'].mean() * 100
month_cancel = month_cancel.sort_values(ascending=False)
print("\n===== 4. 各入住月份取消率 =====")
print(month_cancel.round(2))

plt.figure(figsize=(12, 5))
sns.barplot(x=month_cancel.index, y=month_cancel.values, hue=month_cancel.index, palette='rocket', legend=False)
plt.title('各入住月份取消率')
plt.xticks(rotation=45)
plt.ylabel('取消率 (%)')
plt.show()

# 5. 预订渠道与取消率
channel_cancel = df.groupby('distribution_channel')['is_canceled'].mean() * 100
channel_cancel = channel_cancel.sort_values(ascending=False)
print("\n===== 5. 各预订渠道取消率 =====")
print(channel_cancel.round(2))

plt.figure(figsize=(10, 5))
sns.barplot(x=channel_cancel.index, y=channel_cancel.values, hue=channel_cancel.index, palette='viridis', legend=False)
plt.title('各预订渠道取消率')
plt.ylabel('取消率 (%)')
plt.show()

# 6. 客户类型与取消率
customer_cancel = df.groupby('customer_type')['is_canceled'].mean() * 100
customer_cancel = customer_cancel.sort_values(ascending=False)
print("\n===== 6. 各客户类型取消率 =====")
print(customer_cancel.round(2))

plt.figure(figsize=(8, 5))
sns.barplot(x=customer_cancel.index, y=customer_cancel.values, hue=customer_cancel.index, palette='coolwarm', legend=False)
plt.title('客户类型取消率')
plt.ylabel('取消率 (%)')
plt.show()

# 7. 特殊需求与取消率
df['has_special_request'] = df['total_of_special_requests'] > 0
request_cancel = df.groupby('has_special_request')['is_canceled'].mean() * 100
print("\n===== 7. 有无特殊需求取消率 =====")
print(request_cancel.round(2))

plt.figure(figsize=(6, 4))
sns.barplot(x=['无特殊需求', '有特殊需求'], y=request_cancel.values, hue=['无特殊需求', '有特殊需求'], palette='pastel', legend=False)
plt.title('特殊需求对取消率的影响')
plt.ylabel('取消率 (%)')
plt.show()

# 8. 市场细分与取消率
market_cancel = df.groupby('market_segment')['is_canceled'].mean() * 100
market_cancel = market_cancel.sort_values(ascending=False)
print("\n===== 8. 各市场细分取消率 =====")
print(market_cancel.round(2))

plt.figure(figsize=(10, 5))
sns.barplot(x=market_cancel.index, y=market_cancel.values, hue=market_cancel.index, palette='Set2', legend=False)
plt.title('市场细分取消率')
plt.xticks(rotation=45)
plt.ylabel('取消率 (%)')
plt.show()