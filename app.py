import streamlit as st 
import pandas as pd
import plotly.express as px
st.set_page_config(page_title="titanic analysis dashboard",
                   page_icon="🚢",
                   layout='wide',
                   initial_sidebar_state='expanded')
#css theme
st.markdown("""
<style>

.stApp {
    background-color :#FFFFFF;
    color:#1F2937;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

section[data-testid="stSidebar"] {
    background-color: #172b4d;
}

section[data-testid="stSidebar"] * {
    color: pink !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] {
    background-color: #263d60;
    border-radius: 8px;
}

.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #172b4d;
}

.subtitle {
    color: #64748b;
    font-size: 15px;
    margin-bottom: 20px;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e5eaf2;
    box-shadow: 0 3px 12px rgba(0,0,0,0.04);
    min-height: 110px;
}

.metric-label {
    color: #64748b;
    font-size: 14px;
    font-weight: 600;
}

.metric-value {
    color: #172b4d;
    font-size: 28px;
    font-weight: 800;
    margin-top: 8px;
}

.section-heading {
    color: #172b4d;
    font-size: 25px;
    font-weight: 750;
    margin-top: 0px;
    margin-bottom: 10px;
}

div[data-testid="stPlotlyChart"] {
    background:#FFFFF;
    border: 1px solid #e5eaf2;
    border-radius: 12px;
    padding: 0px;
   
}

.stDownloadButton button,
section[data-testid="stSidebar"] .stButton button {
    border-radius: 10px;
    font-weight: 900;
    font-size: 18px;        /* Font size */
color: white;           /* Text color */
background-color: #F48FB1; /* Button color */
font-weight: 600;      /* Text thickness */
}

.footer {
    text-align: center;
    color: #64748B;
    font-size: 15px;
    padding: 25px;
    border-top: 1px solid #e5eaf2;
}

</style>
""", unsafe_allow_html=True)
st.markdown("""
<style>
.dashboard-header {
    margin: 0;
    padding: 0;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #172b4d;
    margin: 0;
    padding: 0;
}

.subtitle {
    color: #64748b;
    font-size: 15px;
    margin: 2px 0 0 0;
    padding: 0;
}

.section-heading {
    color: #172b4d;
    font-size: 21px;
    font-weight: 750;
    margin: 20px 0 0px 0;
    padding: 0;
}
.survival-heading {
    font-size: 31px;
    font-weight: 850;
    color: #172b4d;
    margin-top: 0px !important;
    margin-bottom: 5px !important;
}
.passengers-heading{
 font-size: 31px;
    font-weight: 850;
    color: #172b4d;
    margin-top: 0px !important;
    margin-bottom: 5px !important;

}
.Age-heading{
font-size: 31px;
    font-weight: 850;
    color: #172b4d;
    margin-top: 0px !important;
    margin-bottom: 5px !important;

}
.Fare-heading{
font-size: 31px;
    font-weight: 850;
    color: #172b4d;
    margin-top: 0px !important;
    margin-bottom: 5px !important;
}
.Embarkation-heading{
font-size: 31px;
    font-weight: 850;
    color: #172b4d;
    margin-top: 0px !important;
    margin-bottom: 5px !important;
}
.Family{font-size: 31px;
    font-weight: 850;
    color: #172b4d;
    margin-top: 0px !important;
    margin-bottom: 5px !important;
}
.deck{
font-size: 31px;
    font-weight: 850;
    color: #172b4d;
    margin-top: 0px !important;
    margin-bottom: 5px !important;}
.correlation{
font-size: 31px;
    font-weight: 850;
    color: #172b4d;
    margin-top: 0px !important;
    margin-bottom: 5px !important;}
.overview{
font-size: 31px;
    font-weight: 850;
    color: #172b4d;
    margin-top: 0px !important;
    margin-bottom: 5px !important;
}
    
    
    

</style>



<div class="dashboard-header">
    <div class="main-title">Titanic Survival Analytics</div>
    <div class="subtitle">Interactive EDA Dashboard</div>
    <div class="section-heading">Key Performance Indicators</div>
</div>

""", unsafe_allow_html=True)
#load data
@st.cache_data
def load_data():
    return pd.read_csv(r"E:\data science  project\titanic dashboard\titanic_dataset.csv")
df=load_data()
required_columns=['PassengerId',"Survived","Pclass",'Sex','Age','SibSp','Parch',"Fare","Cabin",'Embarked',
                  ]
missing_columns=[col for col in required_columns
                 if col not in df.columns]
if missing_columns:
    st.error(f"Mssing required columns:{missing_columns}")
    st.stop()
#data cleaning
#df['Survived'] = df.groupby(['Pclass', 'Sex'])['Survived'].transform(
    #lambda x: x.fillna(x.mode()[0] if not x.mode().empty else 0)
#)
df['Age']=df['Age'].fillna((df['Age']).median())
if not df['Embarked'].mode().empty:
    df['Embarked'].fillna(df['Embarked'].mode()[0])
df['Cabin']=df['Cabin'].fillna('M')
df['Fare']=df.groupby(['Pclass','Sex'])['Fare'].transform(lambda x:x.fillna(x.median()))
 #feature engineering
df['deck']=df['Cabin'].astype(str).str[0]
df['family_size']=df['SibSp']+df['Parch']+1
def transform_family(size):
    if size==1:
        return 'single'
    if size==2:
        return 'small'
    else:
        return 'large'
df['family_type']=df['family_size'].apply(transform_family)
df['individual_fare']=(df['Fare']/df['family_size'])
df['surname']=df['Name'].str.split(",").str[0]
# header

#sidebar filters
st.sidebar.title("🚢 Titanic Analytics")
st.sidebar.caption("Dashboard Navigation")
st.sidebar.divider()
st.sidebar.subheader("Filter Passengers")
gender=st.sidebar.selectbox(
    "gender",['All','male','female'],
    key='gender_filter'
)
pclass=st.sidebar.selectbox(
    'Passangers Class',
    ['All','1','2','3'],
    key='class_filter'
)
embarked=st.sidebar.selectbox(
    "Emabarked port",
    ['All'] + sorted(
        df['Embarked'].dropna().unique().tolist()),
        key="embarked_filter"
    
)
family=st.sidebar.selectbox(
    'family type',
    ['All']+sorted(
        df['family_type'].dropna().unique().tolist()),
    key='family_filter'
    
)
st.sidebar.divider()
def reset_filters():
    st.session_state['gender_filter']="All"
    st.session_state['class_filter']="All"
    st.session_state['embarked_filter']="All"
    st.session_state['family_filter']="All"
st.sidebar.button(
    "Reset filters",
    on_click=reset_filters,
    use_container_width=True
)
st.sidebar.caption("Titanic Dataset | EDA project")
filter_df=df.copy()
if gender!="All":
    filter_df=filter_df[filter_df['Sex']==gender]
if pclass!="All":
      filter_df=filter_df[filter_df['Pclass']==int(pclass)]
if embarked!="All":
    filter_df=filter_df[filter_df['Embarked']==embarked]
if family!="All":
    filter_df=filter_df[filter_df['family_type']==family]

#only surival value not contain missing value
survival_df=filter_df[filter_df['Survived'].notna()]


total_passengers=len(filter_df)
known_outcomes=len(survival_df)
survivors=int((survival_df['Survived']==1).sum())
not_surviors=int((survival_df['Survived']==0).sum())
survival_rate=(survival_df['Survived'].mean()*100
if known_outcomes > 0  else 0)
not_survival_rate=((not_surviors/known_outcomes)*100
                   if known_outcomes > 0 else 0)
average_age=(
    filter_df['Age'].mean()
    if total_passengers>0 else 0
)
col1,col2,col3,col4,col5,col6=st.columns(6)
matrics=[
    ('Total Passengers',f"{total_passengers:,}"),
    ("Known Outcomes",f"{known_outcomes:,}"),
    ("Survivors",f"{survivors:,}"),
    ("Not survivors",f"{not_surviors:,}"),
    ("Survival rate",f"{survival_rate:,.2f}%"),
    ("No survival rate",f"{not_survival_rate:,.2f}%")
]

for col,(label,value) in zip(
    [col1,col2,col3,col4, col5,col6],matrics
):
    with col:
        st.markdown(f"""
        <div class='metric-card'>
         <div class='metric-label'>{label}</div>
         <div class='metric-value'>{value}</div></div>
        """,unsafe_allow_html=True)
st.caption(f"Average passenger age:{average_age:,.1f}years")


CHART_CONFIG={
    "displayModeBar":True,
    "displaylogo":False,
    "responsive":True

}
def show_chart(fig,height=400):
    fig.update_layout(
        template='plotly_white',
        font=dict(family='Arial',
                 color="#172B4D"),
        
    title_font_size=17,
    margin=dict(l=10,
                r=10,
                t=45,
                b=10
                ),
    title={
        
        "font": {"size": 18}
    },
    
    paper_bgcolor="#F48FB1",
    plot_bgcolor="#FFFFFF")
    st.plotly_chart(fig,
                    use_container_width=True,
                    config=CHART_CONFIG)


#survival distribution
st.markdown(
    '<div class="survival-heading">Survival Overview</div>',unsafe_allow_html=True
)
if not survival_df.empty:
    survival_data=(survival_df['Survived'].value_counts().rename(index={0:"not survived",
    1:'Survived'}).rename_axis('Status').reset_index(name='count'))
    fig=px.pie(
        survival_data,
        names='Status',
        values='count',
        hole=0.25,
        color='Status',
        color_discrete_map={
            "Survived":"#0bdc43",
            "Not Survived":"#dc0b0b"

        },title="Passaenger Survival Distribution"
    )
    fig.update_traces(
        textinfo="percent+label",
        hovertemplate="%{label}:%{value}",
        domain=dict(
            x=[0.05,0.95],
            y=[0.05,0.95]
        )
    )
    show_chart(fig)
else:
    st.info(
        "NO known survival records for the selected filters."
    )
#gender and class analysis
st.markdown(
    '<div class="passengers-heading">Passenger Demographic</div>',
    unsafe_allow_html=True
)
col1,col2=st.columns(2)
with col1:
    gender_data=(survival_df.groupby("Sex")['Survived'].mean().mul(100).reset_index(name='Survival Rate'))
    
    fig=px.bar(gender_data,
               x='Sex',
               y='Survival Rate',
               color='Sex',
               text="Survival Rate",
               title='Survival rate by gender'
               
            )
    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition='outside'
    )
    show_chart(fig)
with col2:
    class_data=(filter_df.groupby("Pclass")['Survived'].mean().mul(100).reset_index(name='Survival Rate')
                )
    fig=px.bar(
        class_data,
        x='Pclass',
        y='Survival Rate',
        text='Survival Rate',
        title='Survival Rate by passengers Class',
        
    )
    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition='outside'
    )
    show_chart(fig)

# age analysis
st.markdown(

    '<div class="Age-heading">Age Analysis</div>',
    unsafe_allow_html=True
)
col1,col2=st.columns(2)
with col1:
    fig=px.histogram(
        filter_df,
        x='Age',
        nbins=20,
        title='Passengers Age Distribution',
        color_discrete_sequence=["#dcb90b"]
        
    )
    show_chart(fig)
filter_df['Survival']=filter_df['Survived'].map({
    0:"Not survived",
    1:'survived'}
)
with col2:
    fig=px.histogram(
        filter_df,
        x='Age',
        color='Survival',
        nbins=24,
        title='Age Distribution by Survival',
        barmode='overlay',
        opacity=0.9,
        color_discrete_map={
           "Not survived":"#78056E",
            "survived":"#2563eb",
                
        }
    )
    fig.update_layout(
        bargap=0.09
    )
    fig.update_yaxes(range=[0,100])
   
    show_chart(fig)
#fare analysis
st.markdown(
    '<div class="Fare-heading">Fare Analysis</div>',
    unsafe_allow_html=True
)
col1,col2=st.columns(2)
with col1:
    fig=px.histogram(
        filter_df,
        x="Fare",
        nbins=30,
        title='passengers Fare Distribution',
        color_discrete_sequence=["#2563eb"]

    )
    
    fig.update_yaxes(range=[0,200])
    show_chart(fig,height=400)
with col2:
    fig=px.box(
        filter_df,
        x='Survival',
        y='Fare',
        color='Survival',
        title='Fare by Survival Status',
        color_discrete_map={
                   "Not survived":"#78056E",
                        "survived":"#2563eb",}
                        
    )
    show_chart(fig)
#embarkation analysis
st.markdown(
    '<div class="Embarkation-heading">Embarkation Analysis</div>',
    unsafe_allow_html=True
)
embarked_data=(survival_df.groupby("Embarked")["Survived"].mean().mul(100).reset_index(name='Survival Rate'))
fig=px.bar(
    embarked_data,
    x='Embarked',
    y="Survival Rate",
    color="Embarked",
    text='Survival Rate',#y axis show a survivl rate show,
    title='Survival Rate by Embarkation port'
)
fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition='outside'
    )
show_chart(fig,height=10)
#family analysis
st.markdown(
    '<div class ="Family">Family Analysis</div>',
    unsafe_allow_html=True
)
Family_type_data=(survival_df.groupby('family_type')["Survived"].mean().mul(100).reset_index(name='Survival Rate'))
fig=px.bar(
    Family_type_data,
    x='family_type',
    y='Survival Rate',
    color='family_type',
    
    color_discrete_map={
        'Single': '#FF69B4',
        'Small Family': '#4CAF50',
        'Large Family': '#2196F3'
    },
   
    title='Survival Rate by a Family Type', 
)

fig.update_layout(barmode='group')


show_chart(fig)
#deck analysis
st.markdown(
    '<div class="deck">Deck Analysis</div>',
    unsafe_allow_html=True
)
deck_data=(survival_df.groupby("deck")['Survived'].mean().mul(100).reset_index(name='Survival Rate'))
fig=px.bar(
    deck_data,
    x="deck",
    y='Survival Rate',
    color='Survival Rate'

)
fig.update_layout(
    showlegend=True,
    legend_title_text='deck'
)
show_chart(fig)
#correlation analysis
st.markdown(
    '<div class="correlation">Correlation Analysis</div>',
    unsafe_allow_html=True
)
nummeric_columns=["Survived","Pclass","Age","SibSp","Parch","Fare"]
correlation=survival_df[nummeric_columns].corr()
fig=px.imshow(
    correlation,
    text_auto='.2f',
    color_continuous_scale="RdBu_r",
    zmin=-1,
    zmax=1,
    title='Feature correlation Heatmap'
)
show_chart(fig)
#passanger Data Table
st.markdown(
    '<div class="passengers">Passengers Records</div>',
    unsafe_allow_html=True
)
st.caption(
    f"Showing{len(filter_df):,}passengers records"
)
st.dataframe(
    filter_df,
    use_container_width=True,
    hide_index=True
)
csv=filter_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Filtered Passenger Data",
    data=csv,
    file_name="titanic_filtered_data.csv",
    mime='text/csv'   
)
#project overview
st.markdown(
    '<div class="overview">Project Overview</div>',
    unsafe_allow_html=True
)
st.markdown("""

The **Titanic Survival Analytics Dashboard** is an interactive Exploratory Data Analysis (EDA) project built using **Python, Pandas, Plotly, and Streamlit**.

The dashboard analyzes passenger information to identify the major factors associated with survival, including **gender, passenger class, age, fare, family size, family type, embarkation port, and cabin deck**.

Users can interact with the dashboard using filters and visualize the results through charts, KPIs, and a passenger data table. Filtered passenger records can also be downloaded as a CSV file.

### Key Analysis

- Survival rate by gender and passenger class
- Passenger age and fare distribution
- Survival rate by embarkation port
- Impact of family size and family type on survival
- Survival rate by cabin deck
- Individual fare analysis
- Correlation between numerical features
- Interactive passenger filtering and data download

### Technologies Used

**Python · Pandas · Plotly · Streamlit**
    
""")
#footer
st.markdown("""
<div class="footer">
     Titanic Survival Analytics
Dashboard<br>Built with python, Pandas, plotly, and streamlit<br>
Data Science portfilo project</div>
""",unsafe_allow_html=True)