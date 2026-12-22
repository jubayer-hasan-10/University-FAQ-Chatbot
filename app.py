
import streamlit as st

from chatbot import load_chatbot, get_answer


# Page configuration
st.set_page_config(
    page_title="University FAQ Chatbot",
    page_icon="🎓",
    layout="centered"
)


# Load chatbot
@st.cache_resource
def initialize_chatbot():
    return load_chatbot()


df, vectorizer, faq_vectors = initialize_chatbot()


# Application heading
st.title("🎓 University FAQ Chatbot")

st.write(
    "Welcome! Ask me anything about university "
    "admission, courses, scholarships, fees, and facilities."
)


# Clear chat button
if st.button("Clear Chat"):
    st.session_state.messages = []
    st.rerun()


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])


# Chat input
user_question = st.chat_input(
    "Ask your university question..."
)


# Process user question
if user_question:

    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):
        st.write(user_question)

    # Get chatbot response
    answer, matched_question, score = get_answer(
        user_question,
        df,
        vectorizer,
        faq_vectors
    )

    # Display chatbot response
    with st.chat_message("assistant"):

        st.write(answer)

        if matched_question is not None:

            with st.expander("How did I find this answer?"):
                st.write("Matched FAQ:", matched_question)
                st.write(
                    f"Similarity score: {score:.2%}"
                )

    # Save response
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })


# Sidebar
st.sidebar.title("About this chatbot")

st.sidebar.write(
    "This chatbot uses NLP, TF-IDF, "
    "and Cosine Similarity to find "
    "answers from a university FAQ dataset."
)

st.sidebar.write(
    f"Total FAQ questions: {len(df)}"
)
