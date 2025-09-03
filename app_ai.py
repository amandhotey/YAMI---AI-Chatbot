import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Load model and tokenizer
tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-small")
model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-small")

st.set_page_config(page_title="YAMI AI Chatbot", page_icon="😃", layout="centered")

st.title(" YAMI AI Chatbot 😃")
st.markdown("Chat with me! Ask anything.")

# Initialize session state
if "history" not in st.session_state:
    st.session_state.history = []

# Clear chat button
if st.button("🧹 Clear Chat"):
    st.session_state.history = []

# Input box
user_input = st.text_input("You:", key="input")

def generate_response(user_input):
    new_input_ids = tokenizer.encode(user_input + tokenizer.eos_token, return_tensors="pt")
    
    # Append to history
    bot_input_ids = torch.cat([torch.tensor([]).long()] + st.session_state.history + [new_input_ids], dim=-1) if st.session_state.history else new_input_ids
    
    # Generate response
    output_ids = model.generate(
        bot_input_ids,
        max_length=1000,
        pad_token_id=tokenizer.eos_token_id
    )
    
    response = tokenizer.decode(output_ids[:, bot_input_ids.shape[-1]:][0], skip_special_tokens=True)
    
    # Save history
    st.session_state.history.append(new_input_ids)
    st.session_state.history.append(output_ids[:, bot_input_ids.shape[-1]:])
    
    return response

# If user enters input
if user_input:
    response = generate_response(user_input)
    st.markdown(f"**You:** {user_input}")
    st.markdown(f"**Chatbot:** {response}")

