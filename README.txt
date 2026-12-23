HR ATTRITION PREDICTOR - run in Anaconda Prompt

1. Unzip, then:   cd path\to\hr_attrition_app
2. conda create -n attrition python=3.12 -y
3. conda activate attrition
4. pip install -r requirements.txt
5. streamlit run app.py

preprocessor_tree.pkl was rebuilt (one-hot + standard scaling). To recreate it: python build_preprocessor.py
