import streamlit as st

st.set_page_config(
    layout="wide",
    page_title="Forecast Desktop F4",
    page_icon="⭐"
)

#st.markdown("""
#<style>
#    section[data-testid="stSidebar"] { background-color: #1e3a5f !important; }
#    details summary {
#        background-color: #2a6f97 !important; color: white !important;
#        border-radius: 6px !important; padding: 8px 12px !important; font-weight: 500;
#    }
#</style>
#""", unsafe_allow_html=True)

st.markdown("""
<style>
    section[data-testid="stSidebar"] { 
        background-color: #1e3a5f !important; 
    }
    section[data-testid="stSidebar"] * {
        color: white !important;
    }
    details summary {
        background-color: #2a6f97 !important; 
        color: white !important;
        border-radius: 6px !important; 
        padding: 8px 12px !important; 
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

pg = st.navigation([
    st.Page("pages/Forecast_Desktop.py", title="Forecast Desktop", icon="⭐"),
    st.Page("pages/Tech_Analytical_Desktop.py", title="Tech Analytical Desktop", icon="📊"),
])
pg.run()
