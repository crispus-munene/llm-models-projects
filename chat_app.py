import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

MAX_CHAT_HISTORY=5 #max number of messages to retain in chat history
MAX_NEW_TOKENS=300

device= "cuda" if torch.cuda.is_available() else "cpu"
tokenizer= AutoTokenizer.from_pretrained(MODEL_NAME)
model= AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, dtype="auto", device_map="auto"
).to(device)

chat_history= []

def generate_response(prompt):
    global chat_history

    messages= [
        {
            "role":"system",
            "content": "You are a helpful assistant."
        }
    ]

    #include only the last 5 entries in the chat history
    for entry in chat_history[-MAX_CHAT_HISTORY:]:
        role, content= entry.split(":",1)
        messages.append({
            "role":role,
            "content":content
        })
    #add last user prompt
    messages.append({"role":"user", "content":prompt})

    #convert chat messages to a standardized text format for model
    text= tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    #tokenize
    model_inputs= tokenizer([text], return_tensors="pt").to(device)

    #Generate response
    outputs= model.generate(
        **model_inputs, 
        max_new_tokens=MAX_NEW_TOKENS,        
        pad_token_id=tokenizer.eos_token_id
    )
    generated_ids = outputs[:, model_inputs.input_ids.shape[-1]:]
    #Decode the response:    
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens = True )[0]
    #Append request and response to chat history:    
    chat_history.append(f"user: {prompt}")    
    chat_history.append(f"assistant: {response}")    
    return response

if __name__ == "__main__":
    prompt_1 = "What should I buy at the store to make pancakes? Just make a list of ingredients."
    response_1 = generate_response(prompt_1)
    print(response_1)

    prompt_2 = "I'd like to make it more interesting. Can you suggest a unique ingredient?"    
    response_2 = generate_response(prompt_2)    
    print(response_2)