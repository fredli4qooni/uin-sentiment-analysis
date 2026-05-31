import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from collections import Counter
import os

st.set_page_config(
    page_title='UIN Sentiment Analysis',
    page_icon='',
    layout='wide',
    initial_sidebar_state='expanded'
)

st.markdown("""
<style>
    .metric-card {
        background: #f8f9fa;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        border-left: 4px solid #667eea;
    }
    .negative { border-left-color: #e74c3c; }
    .positive { border-left-color: #27ae60; }
    .neutral  { border-left-color: #f39c12; }
    .insight-box {
        background: #fff3cd;
        border: 1px solid #ffc107;
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    possible_paths = [
        'topic_results.csv',
        'sentiment_results.csv',
        '/content/drive/MyDrive/UIN_Sentiment_Analysis/topic_results.csv',
    ]
    for path in possible_paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            return df
    return generate_demo_data()


def generate_demo_data():
    import numpy as np
    np.random.seed(42)
    n = 500

    sentiments = np.random.choice(['negatif', 'netral', 'positif'], size=n, p=[0.55, 0.25, 0.20])
    topics = np.random.choice(
        ['Prospek Kerja & Karir', 'Kualitas Akademik', 'Akreditasi & Reputasi',
         'Stigma Sosial', 'Fasilitas', 'Biaya & Beasiswa'],
        size=n
    )
    sample_texts_neg = [
        'jangan masuk UIN buang waktu tidak dapat kerja',
        'nyesal kuliah di UIN akreditasi jelek susah cari kerja',
        'dosen UIN tidak kompeten kurikulum ketinggalan jaman',
        'fasilitas kampus UIN sangat memprihatinkan',
        'mending masuk PTN lain daripada UIN rugi waktu uang',
    ]
    texts = [sample_texts_neg[i % 5] if s == 'negatif' else f'komentar {s} tentang UIN' for i, s in enumerate(sentiments)]

    return pd.DataFrame({
        'text_original': texts,
        'text_clean': texts,
        'sentiment': sentiments,
        'confidence': np.random.uniform(0.7, 0.99, n).round(3),
        'like_count': np.random.randint(0, 200, n),
        'topic_label': [t if s == 'negatif' else None for t, s in zip(topics, sentiments)],
        'video_title': np.random.choice(['Review UIN 2024', 'Jujur tentang UIN', 'Pengalaman di UIN', 'Kampus UIN Worth It?'], n),
        'search_query': np.random.choice(['jujur tentang UIN', 'review UIN', 'pengalaman kuliah UIN'], n),
        'published_at': pd.date_range('2022-01-01', periods=n, freq='6h').astype(str),
    })


df = load_data()

if 'sentiment' not in df.columns:
    st.error('❌ Kolom "sentiment" tidak ditemukan. Pastikan file sentiment_results.csv sudah tersedia.')
    st.stop()

is_demo = len(df) <= 500 and 'komentar' in str(df['text_original'].iloc[0])

with st.sidebar:
    st.image('https://upload.wikimedia.org/wikipedia/commons/thumb/4/4d/Logo_UIN_Jakarta.png/200px-Logo_UIN_Jakarta.png',
             width=80)
    st.title('UIN Sentiment')
    st.markdown('**Analisis Sentimen Komentar YouTube tentang UIN Indonesia**')
    st.divider()

    if is_demo:
        st.warning('⚠️ Mode Demo\nUpload file CSV hasil analisis untuk data asli.')

    # Filter sentimen
    st.subheader('Filter')
    selected_sentiment = st.multiselect(
        'Sentimen',
        options=['negatif', 'netral', 'positif'],
        default=['negatif', 'netral', 'positif']
    )

    if 'search_query' in df.columns:
        queries = ['Semua'] + sorted(df['search_query'].dropna().unique().tolist())
        selected_query = st.selectbox('Keyword Pencarian', queries)
    else:
        selected_query = 'Semua'

    min_conf = st.slider('Min. Confidence', 0.0, 1.0, 0.5, 0.05)

    st.divider()
    st.caption('UIN Sentiment Analysis Project\nDibuat dengan Python + Streamlit')

df_filtered = df[df['sentiment'].isin(selected_sentiment)]
df_filtered = df_filtered[df_filtered['confidence'] >= min_conf]
if selected_query != 'Semua' and 'search_query' in df_filtered.columns:
    df_filtered = df_filtered[df_filtered['search_query'] == selected_query]


st.title(' Analisis Sentimen Negatif tentang UIN Indonesia')
st.markdown('**Mengungkap narasi dan persepsi masyarakat terhadap Universitas Islam Negeri dari komentar YouTube**')

if is_demo:
    st.info(' Menampilkan **data demo** — jalankan notebook scraping & analisis untuk data asli.')

st.divider()

col1, col2, col3, col4 = st.columns(4)

total = len(df_filtered)
neg_count = len(df_filtered[df_filtered['sentiment'] == 'negatif'])
pos_count = len(df_filtered[df_filtered['sentiment'] == 'positif'])
neu_count = len(df_filtered[df_filtered['sentiment'] == 'netral'])

with col1:
    st.metric(' Total Komentar', f'{total:,}')
with col2:
    st.metric('😠 Negatif', f'{neg_count:,}', f'{neg_count/max(total,1)*100:.1f}%')
with col3:
    st.metric('😐 Netral', f'{neu_count:,}', f'{neu_count/max(total,1)*100:.1f}%')
with col4:
    st.metric('😊 Positif', f'{pos_count:,}', f'{pos_count/max(total,1)*100:.1f}%')

st.divider()

col_left, col_right = st.columns([1, 1.5])

with col_left:
    st.subheader(' Distribusi Sentimen')
    sentiment_counts = df_filtered['sentiment'].value_counts().reset_index()
    sentiment_counts.columns = ['Sentimen', 'Jumlah']

    color_map = {'negatif': '#e74c3c', 'netral': '#f39c12', 'positif': '#27ae60'}
    fig_pie = px.pie(
        sentiment_counts,
        names='Sentimen',
        values='Jumlah',
        color='Sentimen',
        color_discrete_map=color_map,
        hole=0.4
    )
    fig_pie.update_traces(textposition='inside', textinfo='percent+label')
    fig_pie.update_layout(showlegend=False, height=320, margin=dict(t=20, b=20))
    st.plotly_chart(fig_pie, use_container_width=True)

with col_right:
    st.subheader('🏷️ Topik Keluhan Terbanyak')
    if 'topic_label' in df_filtered.columns:
        df_topics = df_filtered[
            (df_filtered['sentiment'] == 'negatif') &
            (df_filtered['topic_label'].notna()) &
            (df_filtered['topic_label'] != 'Tidak Terklasifikasi')
        ]
        if len(df_topics) > 0:
            topic_counts = df_topics['topic_label'].value_counts().head(8).reset_index()
            topic_counts.columns = ['Topik', 'Jumlah']
            fig_bar = px.bar(
                topic_counts, x='Jumlah', y='Topik', orientation='h',
                color='Jumlah', color_continuous_scale='Reds',
                text='Jumlah'
            )
            fig_bar.update_traces(textposition='outside')
            fig_bar.update_layout(
                height=320, showlegend=False,
                yaxis={'categoryorder': 'total ascending'},
                margin=dict(t=20, b=20)
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info('Topic modeling belum dijalankan. Jalankan notebook 04 terlebih dahulu.')
    else:
        st.info('Kolom topic_label tidak tersedia.')


st.subheader('☁️ Word Cloud')
wc_col1, wc_col2 = st.columns(2)

def make_wordcloud(texts, title, colormap='Reds'):
    all_text = ' '.join([str(t) for t in texts if isinstance(t, str)])
    if not all_text.strip():
        return None
    wc = WordCloud(
        width=600, height=300,
        background_color='white',
        colormap=colormap,
        max_words=80,
        collocations=False,
        font_path=None
    ).generate(all_text)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=10)
    return fig

with wc_col1:
    neg_texts = df_filtered[df_filtered['sentiment'] == 'negatif']['text_clean'].dropna()
    if len(neg_texts) > 0:
        fig_wc = make_wordcloud(neg_texts, '😠 Kata Dominan — Komentar Negatif', 'Reds')
        if fig_wc:
            st.pyplot(fig_wc)
            plt.close()

with wc_col2:
    pos_texts = df_filtered[df_filtered['sentiment'] == 'positif']['text_clean'].dropna()
    if len(pos_texts) > 0:
        fig_wc = make_wordcloud(pos_texts, '😊 Kata Dominan — Komentar Positif', 'Greens')
        if fig_wc:
            st.pyplot(fig_wc)
            plt.close()
    else:
        st.info('Tidak ada komentar positif di filter saat ini.')

st.subheader('📹 Sentimen per Video')

video_pivot = df_filtered.groupby(['video_title', 'sentiment']).size().unstack(fill_value=0).reset_index()

for s in ['negatif', 'netral', 'positif']:
    if s not in video_pivot.columns:
        video_pivot[s] = 0

video_pivot['total'] = video_pivot[['negatif', 'netral', 'positif']].sum(axis=1)
video_pivot['pct_negatif'] = (video_pivot['negatif'] / video_pivot['total'] * 100).round(1)
video_pivot = video_pivot.sort_values('pct_negatif', ascending=False).head(10)

video_pivot['video_short'] = video_pivot['video_title'].str[:50] + '...'

fig_video = go.Figure()
for sentiment, color in [('negatif', '#e74c3c'), ('netral', '#f39c12'), ('positif', '#27ae60')]:
    if sentiment in video_pivot.columns:
        fig_video.add_trace(go.Bar(
            name=sentiment.capitalize(),
            y=video_pivot['video_short'],
            x=video_pivot[sentiment],
            orientation='h',
            marker_color=color,
        ))

fig_video.update_layout(
    barmode='stack',
    height=400,
    legend=dict(orientation='h', y=1.05),
    margin=dict(t=20, b=20),
    yaxis={'categoryorder': 'total ascending'}
)
st.plotly_chart(fig_video, use_container_width=True)

st.subheader('🔥 Komentar Negatif Paling Banyak Dilike')

df_top_neg = df_filtered[df_filtered['sentiment'] == 'negatif'].copy()
df_top_neg = df_top_neg.sort_values('like_count', ascending=False).head(10)

if len(df_top_neg) > 0:
    display_cols = ['text_original', 'like_count', 'confidence', 'video_title']
    available_cols = [c for c in display_cols if c in df_top_neg.columns]
    rename_map = {
        'text_original': 'Komentar',
        'like_count': '👍 Like',
        'confidence': 'Conf.',
        'video_title': 'Video'
    }
    df_display = df_top_neg[available_cols].rename(columns=rename_map)
    df_display['Komentar'] = df_display['Komentar'].str[:120] + '...'
    st.dataframe(df_display, use_container_width=True, hide_index=True)
else:
    st.info('Tidak ada data untuk ditampilkan.')

st.divider()
st.subheader('💡 Key Insights')
 
neg_pct = neg_count / max(total, 1) * 100
 
insight_col1, insight_col2 = st.columns(2)
 
with insight_col1:
    st.markdown(f"""
    <div class="insight-box">
    <span style="color:#1a1a1a">
    <b>Temuan Utama</b><br><br>
    • <b>{neg_pct:.1f}%</b> komentar bersifat negatif dari total <b>{total:,}</b> sampel<br>
    • Sentimen negatif mendominasi diskusi publik tentang UIN<br>
    • Komentar negatif cenderung mendapat lebih banyak <i>like</i> (validasi sosial)
    </span>
    </div>
    """, unsafe_allow_html=True)
 
with insight_col2:
    if 'topic_label' in df.columns:
        top_topic = df[df['sentiment'] == 'negatif']['topic_label'].value_counts()
        top_topic_name = top_topic.index[0] if len(top_topic) > 0 else 'Belum dianalisis'
        st.markdown(f"""
        <div class="insight-box">
        <span style="color:#1a1a1a">
        <b>🏷️ Topik Keluhan Dominan</b><br><br>
        • Narasi terbanyak: <b>{top_topic_name}</b><br>
        • Keluhan bersifat berulang & konsisten lintas video<br>
        • Diperkuat oleh komentar dengan ratusan <i>like</i>
        </span>
        </div>
        """, unsafe_allow_html=True)

st.divider()
st.caption('UIN Sentiment Analysis | fredli4qoni | Python, HuggingFace IndoBERT, BERTopic & Streamlit')
