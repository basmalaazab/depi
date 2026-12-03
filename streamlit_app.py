import streamlit as st

st.set_page_config(
    page_title="Adaptive Tutor AI",
    page_icon=":material/school:",
    layout="wide",
)

page = st.navigation(
    [
        st.Page("app_pages/student.py", title="Student dashboard", icon=":material/school:", default=True),
        st.Page("app_pages/teacher.py", title="Teacher dashboard", icon=":material/rate_review:"),
        st.Page("app_pages/dataset_lab.py", title="Dataset lab", icon=":material/analytics:"),
        st.Page("app_pages/gemini_lab.py", title="Gemini research lab", icon=":material/psychology:"),
    ],
    position="sidebar",
)
page.run()
