import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Загрузка данных
@st.cache_data
def load_data():
    df = pd.read_csv('car_sales_analysis_dataset.csv')
    # Добавляем текстовое поле для TF-IDF (название + компания)
    df['text'] = df['Car_Name'] + " " + df['Company']
    return df

df = load_data()

# TF-IDF векторизатор
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df['text'])

st.title("Рекомендательная система подбора автомобилей")
st.markdown("### Настройте параметры поиска")

# ----- Боковая панель с фильтрами -----
st.sidebar.header("Параметры автомобиля")

# Бюджет (цена продажи)
min_price = int(df['Selling_Price'].min())
max_price = int(df['Selling_Price'].max())
budget = st.sidebar.slider("Бюджет (руб.)", min_price, max_price, (min_price, max_price))

# Тип топлива
fuel_options = ["Любой"] + sorted(df['Fuel_Type'].unique())
fuel = st.sidebar.selectbox("Тип топлива", fuel_options)

# Коробка передач
trans_options = ["Любая"] + sorted(df['Transmission'].unique())
trans = st.sidebar.selectbox("Коробка передач", trans_options)

# Год выпуска
min_year = int(df['Year'].min())
max_year = int(df['Year'].max())
year_range = st.sidebar.slider("Год выпуска", min_year, max_year, (min_year, max_year))

# Расход топлива (Mileage)
min_mileage = float(df['Mileage'].min())
max_mileage = float(df['Mileage'].max())
mileage_min = st.sidebar.number_input("Минимальный расход (км/л)", min_value=min_mileage, max_value=max_mileage, value=min_mileage)

# Объём двигателя
min_cc = int(df['Engine_CC'].min())
max_cc = int(df['Engine_CC'].max())
cc_range = st.sidebar.slider("Объём двигателя (куб.см)", min_cc, max_cc, (min_cc, max_cc))

# Свободный текстовый запрос
text_query = st.sidebar.text_input("Текстовый запрос (например, 'надёжный седан')")

# Кнопка запуска подбора
if st.sidebar.button("Подобрать автомобили"):
    filtered = df.copy()
    
    # 1. Фильтрация по бюджету
    filtered = filtered[(filtered['Selling_Price'] >= budget[0]) & (filtered['Selling_Price'] <= budget[1])]
    
    # 2. Фильтр по топливу
    if fuel != "Любой":
        filtered = filtered[filtered['Fuel_Type'] == fuel]
    
    # 3. Фильтр по коробке
    if trans != "Любая":
        filtered = filtered[filtered['Transmission'] == trans]
    
    # 4. Фильтр по году
    filtered = filtered[(filtered['Year'] >= year_range[0]) & (filtered['Year'] <= year_range[1])]
    
    # 5. Фильтр по расходу
    filtered = filtered[filtered['Mileage'] >= mileage_min]
    
    # 6. Фильтр по объёму двигателя
    filtered = filtered[(filtered['Engine_CC'] >= cc_range[0]) & (filtered['Engine_CC'] <= cc_range[1])]
    
    if filtered.empty:
        st.warning("Нет автомобилей, соответствующих выбранным фильтрам. Расширьте критерии.")
    else:
        # Скоринг
        def calculate_score(row, budget, year_range, fuel, trans, mileage_min, cc_range, text_query, all_rows):
            score = 0
            # Бюджет (10 баллов, если в диапазоне)
            if budget[0] <= row['Selling_Price'] <= budget[1]:
                score += 10
            # Год (до 8 баллов: чем ближе к желаемому, тем выше)
            if year_range[0] <= row['Year'] <= year_range[1]:
                score += 8
            # Топливо
            if fuel == "Любой" or row['Fuel_Type'] == fuel:
                score += 7
            # Коробка
            if trans == "Любая" or row['Transmission'] == trans:
                score += 7
            # Расход (чем выше расход, тем лучше – нормализуем)
            mileage_norm = (row['Mileage'] - df['Mileage'].min()) / (df['Mileage'].max() - df['Mileage'].min())
            score += mileage_norm * 6
            # Объём двигателя (чем ближе к среднему желаемого диапазона, тем лучше)
            desired_cc_mid = (cc_range[0] + cc_range[1]) / 2
            cc_diff = abs(row['Engine_CC'] - desired_cc_mid) / (max_cc - min_cc)
            score += (1 - cc_diff) * 5
            # Текстовая похожесть (если задан запрос)
            if text_query.strip():
                # Векторизуем запрос и товар
                query_vec = vectorizer.transform([text_query])
                product_vec = tfidf_matrix[all_rows[all_rows['Car_Name'] == row['Car_Name']].index[0]]
                sim = cosine_similarity(query_vec, product_vec)[0][0]
                score += sim * 15
            return score
        
        # Добавляем баллы
        scores = []
        for idx, row in filtered.iterrows():
            score = calculate_score(row, budget, year_range, fuel, trans, mileage_min, cc_range, text_query, df)
            scores.append((row, score))
        
        # Сортировка
        scores.sort(key=lambda x: x[1], reverse=True)
        top_n = scores[:5]  # TOP-5 рекомендаций
        
        st.subheader("Рекомендованные автомобили")
        for car, score in top_n:
            st.markdown(f"### {car['Car_Name']} ({car['Company']})")
            st.write(f"**Цена:** {car['Selling_Price']:,.0f} руб. | **Год:** {car['Year']} | **Топливо:** {car['Fuel_Type']}")
            st.write(f"**Коробка:** {car['Transmission']} | **Расход:** {car['Mileage']} км/л | **Объём:** {car['Engine_CC']} куб.см")
            st.write(f"**Балл релевантности:** {score:.2f}")
            st.divider()
    
# Показ всех автомобилей (для ознакомления)
if st.checkbox("Показать все автомобили в базе"):
    st.dataframe(df)