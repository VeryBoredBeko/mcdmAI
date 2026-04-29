import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


def run_clustering_pipeline(file_path, n_clusters=5):
    # 1. Загрузка данных
    df = pd.read_csv(file_path, encoding="windows-1251", sep=';', decimal=',')

    # Сохраняем марки для подписей
    labels = df['Марки'].values

    # Подготовка признаков (удаляем текстовые колонки)
    X_raw = df.drop(columns=['Марки', 'Специфика'])

    # 2. Предобработка
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X_raw)

    # Для кластеризации StandardScaler ОБЯЗАТЕЛЕН
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    # 3. Кластеризация (K-Means)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(X_scaled)

    # 4. Понижение размерности до 2D для отрисовки (PCA)
    pca = PCA(n_components=2)
    pca_data = pca.fit_transform(X_scaled)
    df['PCA1'] = pca_data[:, 0]
    df['PCA2'] = pca_data[:, 1]

    # 5. Визуализация
    plt.figure(figsize=(14, 10))

    # Рисуем точки, раскрашенные по кластерам
    scatter = sns.scatterplot(
        data=df, x='PCA1', y='PCA2',
        hue='Cluster', palette='viridis',
        s=100, style='Cluster', markers=True, edgecolors='black'
    )

    # 6. Добавление указателей марок
    # Чтобы не загромождать график, подпишем каждую 2-ю или 3-ю точку,
    # либо можно подписать все, если данных немного
    for i in range(df.shape[0]):
        plt.text(
            df.PCA1[i] + 0.05, df.PCA2[i] + 0.05,
            str(labels[i]),
            fontsize=9, alpha=0.8, weight='semibold'
        )

    plt.title(f'Кластеризация материалов (K-Means, k={n_clusters})', fontsize=15)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(title='Номер кластера', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()

    return df


# Запуск
if __name__ == "__main__":
    path = "../static/silver_dataset.csv"
    # Попробуйте разное количество кластеров (например, 3, 5 или 7)
    clustered_df = run_clustering_pipeline(path, n_clusters=5)