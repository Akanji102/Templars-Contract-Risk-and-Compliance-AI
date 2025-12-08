# legal_ai_app_with_model.py
import streamlit as st
import torch
import torch.nn as nn
from transformers import BertTokenizer, BertModel
import numpy as np
import pandas as pd
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px


# ======================
# 1. LOAD TRAINED MODEL
# ======================
@st.cache_resource
def load_legal_model(model_path="best_model.pt"):
    """Load the trained PyTorch model"""
    try:
        # Define the same model architecture as training
        class LegalRiskClassifier(nn.Module):
            def __init__(self, bert_model_name='bert-base-uncased', num_classes=6):
                super().__init__()
                self.bert = BertModel.from_pretrained(bert_model_name)
                self.dropout = nn.Dropout(0.3)
                self.fc = nn.Linear(768, num_classes)

            def forward(self, input_ids, attention_mask):
                outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
                pooled_output = outputs.pooler_output
                x = self.dropout(pooled_output)
                logits = self.fc(x)
                return logits

        # Initialize model
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = LegalRiskClassifier()

        # Load trained weights
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()

        # Load tokenizer
        tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

        return model, tokenizer, device

    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None, None


# ======================
# 2. PREDICTION FUNCTION
# ======================
def predict_contract_risk(model, tokenizer, device, contract_text, max_length=512):
    """Predict risk for a contract"""
    # Tokenize
    encoding = tokenizer.encode_plus(
        contract_text,
        add_special_tokens=True,
        max_length=max_length,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )

    # Move to device
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    # Predict
    with torch.no_grad():
        outputs = model(input_ids, attention_mask)
        probabilities = torch.softmax(outputs, dim=1)

    # Risk categories from your training
    risk_categories = [
        'unlimited_liability',
        'broad_indemnification',
        'auto_renewal',
        'short_termination',
        'no_warranty',
        'jurisdiction'
    ]

    # Compliance categories (1 - risk)
    compliance_categories = [
        'liability_limit',
        'indemnification_limit',
        'renewal_notice',
        'termination_notice',
        'warranty_provision',
        'jurisdiction_fair'
    ]

    results = {}
    for i, (risk_cat, comp_cat) in enumerate(zip(risk_categories, compliance_categories)):
        risk_prob = probabilities[0][i].item()
        comp_prob = 1 - risk_prob

        results[risk_cat] = risk_prob
        results[comp_cat] = comp_prob

    # Calculate overall risk
    overall_risk = sum([results[cat] for cat in risk_categories]) / len(risk_categories)

    return {
        'overall_risk': overall_risk,
        'risk_level': get_risk_level(overall_risk),
        'category_scores': results,
        'confidence': max(probabilities[0]).item()
    }


def get_risk_level(risk_score):
    """Convert risk score to level"""
    if risk_score >= 0.8:
        return "CRITICAL"
    elif risk_score >= 0.6:
        return "HIGH"
    elif risk_score >= 0.4:
        return "MEDIUM"
    else:
        return "LOW"


# ======================
# 3. STREAMLIT UI
# ======================
def main():
    st.set_page_config(
        page_title="Legal AI Risk Analyzer",
        page_icon="⚖️",
        layout="wide"
    )

    # Sidebar
    st.sidebar.title("⚖️ Legal AI Analyzer")
    st.sidebar.markdown("---")

    # Load model
    with st.sidebar.expander("🔧 Model Configuration", expanded=True):
        model_status = st.empty()
        model_path = st.text_input("Model Path", "models/best_model.pt")

        if st.button("🔄 Load Model"):
            with st.spinner("Loading model..."):
                model, tokenizer, device = load_legal_model(model_path)
                if model:
                    model_status.success("✅ Model loaded successfully!")
                    st.session_state['model'] = model
                    st.session_state['tokenizer'] = tokenizer
                    st.session_state['device'] = device
                else:
                    model_status.error("❌ Failed to load model")

    st.sidebar.markdown("---")
    st.sidebar.info("""
    **📊 Model Performance:**
    - Accuracy: 80.52%
    - F1 Score: 80.89%
    - Precision: 84.53%
    - Recall: 80.52%
    """)

    # Main content
    st.title("⚖️ Legal Contract Risk Analyzer")
    st.markdown("AI-powered contract review using trained deep learning model")

    # Tabs
    tab1, tab2, tab3 = st.tabs(["📄 Analyze Contract", "📊 Model Metrics", "ℹ️ About"])

    with tab1:
        st.header("Contract Analysis")

        # Input methods
        input_method = st.radio("Input Method:", ["📝 Paste Text", "📤 Upload File"])

        contract_text = ""

        if input_method == "📝 Paste Text":
            contract_text = st.text_area(
                "Paste contract text here:",
                height=300,
                placeholder="Paste your contract text here..."
            )
        else:
            uploaded_file = st.file_uploader("Upload contract (PDF/TXT)", type=['pdf', 'txt'])
            if uploaded_file:
                if uploaded_file.type == "application/pdf":
                    # Extract text from PDF
                    import PyPDF2
                    pdf_reader = PyPDF2.PdfReader(uploaded_file)
                    contract_text = ""
                    for page in pdf_reader.pages:
                        contract_text += page.extract_text()
                else:
                    contract_text = uploaded_file.read().decode()

        if st.button("🔍 Analyze Contract", type="primary") and contract_text:
            if 'model' not in st.session_state:
                st.error("Please load the model first from the sidebar!")
            else:
                with st.spinner("Analyzing contract..."):
                    # Get prediction
                    results = predict_contract_risk(
                        st.session_state['model'],
                        st.session_state['tokenizer'],
                        st.session_state['device'],
                        contract_text
                    )

                    # Display results
                    col1, col2, col3 = st.columns(3)

                    with col1:
                        risk_color = {
                            "CRITICAL": "red",
                            "HIGH": "orange",
                            "MEDIUM": "yellow",
                            "LOW": "green"
                        }[results['risk_level']]

                        st.metric(
                            "Overall Risk Level",
                            results['risk_level'],
                            f"{results['overall_risk'] * 100:.1f}%"
                        )

                    with col2:
                        st.metric(
                            "Model Confidence",
                            f"{results['confidence'] * 100:.1f}%",
                            "Certainty"
                        )

                    with col3:
                        st.metric(
                            "Risk Score",
                            f"{results['overall_risk'] * 100:.0f}/100",
                            "Overall Assessment"
                        )

                    # Risk categories
                    st.subheader("📊 Risk Category Analysis")

                    risk_data = []
                    for cat in ['unlimited_liability', 'broad_indemnification', 'auto_renewal',
                                'short_termination', 'no_warranty', 'jurisdiction']:
                        risk_score = results['category_scores'][cat]
                        comp_score = results['category_scores'][cat.replace('_', '_')]

                        risk_data.append({
                            'Category': cat.replace('_', ' ').title(),
                            'Risk Score': risk_score,
                            'Compliance Score': comp_score,
                            'Status': '⚠️ High Risk' if risk_score > 0.6 else '⚠️ Medium Risk' if risk_score > 0.4 else '✅ Low Risk'
                        })

                    df = pd.DataFrame(risk_data)
                    st.dataframe(df, use_container_width=True)

                    # Visualizations
                    col1, col2 = st.columns(2)

                    with col1:
                        # Risk distribution pie chart
                        fig1 = px.pie(
                            df,
                            values='Risk Score',
                            names='Category',
                            title='Risk Distribution',
                            color_discrete_sequence=px.colors.sequential.Reds
                        )
                        st.plotly_chart(fig1, use_container_width=True)

                    with col2:
                        # Compliance radar chart
                        categories = [cat.replace('_', ' ').title() for cat in df['Category']]
                        comp_scores = df['Compliance Score'].tolist()

                        fig2 = go.Figure(data=go.Scatterpolar(
                            r=comp_scores + [comp_scores[0]],
                            theta=categories + [categories[0]],
                            fill='toself',
                            name='Compliance'
                        ))

                        fig2.update_layout(
                            polar=dict(
                                radialaxis=dict(
                                    visible=True,
                                    range=[0, 1]
                                )),
                            showlegend=False,
                            title="Compliance Radar Chart"
                        )

                        st.plotly_chart(fig2, use_container_width=True)

                    # Recommendations
                    st.subheader("🔧 Recommendations")

                    high_risk_cats = df[df['Risk Score'] > 0.6]['Category'].tolist()

                    if high_risk_cats:
                        st.warning("⚠️ **High Risk Areas Detected:**")
                        for cat in high_risk_cats:
                            st.write(f"- **{cat}**: Consider negotiating this clause")

                        st.info("""
                        **Suggested Actions:**
                        1. Review highlighted clauses with legal counsel
                        2. Request modifications to risk clauses
                        3. Add specific limitations and caps
                        4. Ensure proper notice periods
                        """)
                    else:
                        st.success("✅ No critical risks detected. Standard review recommended.")

    with tab2:
        st.header("Model Performance Metrics")

        # Model metrics visualization
        metrics = {
            'Accuracy': 0.8052,
            'F1 Score': 0.8089,
            'Precision': 0.8453,
            'Recall': 0.8052,
            'Loss': 0.3117
        }

        fig = go.Figure(data=[
            go.Bar(
                x=list(metrics.keys()),
                y=list(metrics.values()),
                text=[f"{v * 100:.1f}%" if k != 'Loss' else f"{v:.3f}" for k, v in metrics.items()],
                textposition='auto',
                marker_color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6B2737']
            )
        ])

        fig.update_layout(
            title="Model Performance Metrics",
            yaxis_title="Score",
            yaxis_range=[0, 1]
        )

        st.plotly_chart(fig, use_container_width=True)

        # Confusion matrix (example)
        st.subheader("Model Interpretation")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            **📈 What These Metrics Mean:**

            **Accuracy (80.5%):**
            - 4 out of 5 predictions are correct
            - Strong for legal text analysis

            **Precision (84.5%):**
            - When model says "risk", it's correct 84.5% of time
            - Low false positive rate

            **Recall (80.5%):**
            - Captures 80.5% of actual risks
            - Good coverage of actual issues
            """)

        with col2:
            st.markdown("""
            **🎯 Model Strengths:**

            • **High Precision**: Rarely cries wolf
            • **Balanced Performance**: Good F1 score
            • **Legal Expertise**: Trained on contract patterns
            • **Consistent**: Similar train/test results

            **⚠️ Limitations:**

            • Misses ~20% of actual risks
            • May need domain-specific fine-tuning
            • Performance varies by contract type
            """)

    with tab3:
        st.header("About the System")

        st.markdown("""
        ## 🤖 AI-Powered Legal Risk Analysis

        This system uses a BERT-based deep learning model trained on thousands of contracts
        to identify potential legal risks.

        ### Model Architecture:
        - **Base Model**: BERT (Bidirectional Encoder Representations from Transformers)
        - **Training**: 15 epochs with validation
        - **Dataset**: Annotated legal contracts
        - **Output**: 6 risk category probabilities

        ### Risk Categories Detected:
        1. **Unlimited Liability** - Critical financial exposure
        2. **Broad Indemnification** - Overly wide protection clauses
        3. **Auto Renewal** - Automatic contract extensions
        4. **Short Termination** - Insufficient notice periods
        5. **No Warranty** - "As-is" provisions
        6. **Jurisdiction Issues** - Unfavorable legal venues

        ### How It Works:
        1. Text extraction from contract
        2. BERT tokenization and encoding
        3. Deep learning prediction
        4. Risk scoring and visualization
        5. Actionable recommendations

        ### Model Training Details:
        - **Final Loss**: 0.3117
        - **Validation Accuracy**: 82.89%
        - **F1 Score**: 80.89%
        - **Training Time**: ~6 minutes

        The model achieves professional-grade performance suitable for
        preliminary contract review and risk assessment.
        """)


if __name__ == "__main__":
    main()
