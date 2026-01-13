import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
from sklearn.cluster import KMeans

# 1. 웹 페이지 기본 설정
st.set_page_config(page_title="한라산 영실 제설 최적화", layout="wide")

# 2. 데이터 로드 함수
@st.cache_data
def load_data():
    # 업로드한 파일명과 동일해야 합니다.
    df = pd.read_csv('제주특별자치도_한라산영실적설데이터정보_20210303.csv', encoding='cp949')
    # 시간대별 데이터 중 최대치를 추출하여 분석에 활용
    hour_cols = [f'{i}시' for i in range(1, 25)]
    df['max_snow'] = df[hour_cols].max(axis=1)
    return df

st.title("❄️ 한라산 영실 제설 자원 최적 배치 시스템")
st.markdown("본 시스템은 **한라산 영실의 실제 적설 데이터**를 기반으로 제설 기지의 최적 위치를 제안합니다.")

try:
    df_snow = load_data()
    avg_snow = df_snow['max_snow'].mean()

    # 분석을 위한 가상 지점 설정 (영실 인근 주요 포인트)
    locations = [
        {"name": "영실 매표소", "lat": 33.3425, "lon": 126.4745},
        {"name": "영실 휴게소", "lat": 33.3400, "lon": 126.4800},
        {"name": "영실 탐방로 입구", "lat": 33.3450, "lon": 126.4700},
        {"name": "1100고지 습지", "lat": 33.3578, "lon": 126.4631},
        {"name": "어리목 삼거리", "lat": 33.3917, "lon": 126.4935}
    ]

    # 적설 데이터를 각 지점의 위험 지수로 변환
    sim_data = []
    for loc in locations:
        np.random.seed(len(loc['name'])) # 고정값 생성을 위한 시드
        risk_weight = np.random.uniform(0.8, 1.5)
        sim_data.append({**loc, "risk_score": avg_snow * risk_weight})
    
    df_loc = pd.DataFrame(sim_data)

    # 3. 사이드바 제어판
    st.sidebar.header("🕹️ 시뮬레이션 설정")
    n_depots = st.sidebar.slider("설치할 제설 기지(창고) 개수", 1, 4, 2)
    st.sidebar.write(f"현재 평균 적설량: {avg_snow:.2f}cm")

    # 4. 최적화 알고리즘 실행
    kmeans = KMeans(n_clusters=n_depots, random_state=42)
    kmeans.fit(df_loc[['lat', 'lon']], sample_weight=df_loc['risk_score'])
    centers = kmeans.cluster_centers_

    # 5. 화면 레이아웃 (지도 및 데이터)
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("📍 최적 기지 배치 지도")
        m = folium.Map(location=[33.355, 126.475], zoom_start=13)
        
        # 위험 지점 표시
        for _, row in df_loc.iterrows():
            folium.CircleMarker(
                location=[row['lat'], row['lon']],
                radius=row['risk_score'] * 4,
                popup=f"{row['name']} (위험도: {row['risk_score']:.1f})",
                color='#3186cc', fill=True, fill_opacity=0.6
            ).add_to(m)
            
        # 최적화된 기지 위치 표시
        for i, center in enumerate(centers):
            folium.Marker(
                location=[center[0], center[1]],
                popup=f"제설 기지 {i+1}",
                icon=folium.Icon(color='red', icon='truck', prefix='fa')
            ).add_to(m)
            
        st_folium(m, width="100%", height=550)

    with col2:
        st.subheader("📊 지점별 위험도 산출")
        st.table(df_loc[['name', 'risk_score']].rename(columns={'name': '지점명', 'risk_score': '위험지수'}))
        st.success("빨간색 트럭 아이콘이 현재 데이터 기준 가장 효율적인 제설 자원 배치 장소입니다.")

except Exception as e:
    st.error(f"데이터 파일을 읽는 중 오류가 발생했습니다. 파일명을 확인해 주세요: {e}")