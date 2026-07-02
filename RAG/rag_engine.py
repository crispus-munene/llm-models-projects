import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

def split_text(text: str, size=500, overlap=100):
    """text splitting function to create fixed-size chunks with overlap"""
    words= text.split()
    chunks= []
    start=0
    while start < len(words):
        end= start + size
        chunk= " ".join(words[start:end])
        chunks.append(chunk)
        start += size - overlap
        if end >= len(words):
            break
    return chunks

embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

bnb_config= BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_threshold=6.0,
    llm_int8_skip_modules=None,
    llm_int8_enable_fp32_cpu_offload=False
)

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
model= AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config, device_map="cpu"
)
tokenizer = AutoTokenizer.from_pretrained(model_id)

#Load
doc_urls = [
    "https://en.wikipedia.org/wiki/Snow_White_and_the_Seven_Dwarfs",
    "https://en.wikipedia.org/wiki/Pinocchio_(1940_film)",
    "https://en.wikipedia.org/wiki/Fantasia_(1940_film)",
    "https://en.wikipedia.org/wiki/Dumbo_(film)",
    "https://en.wikipedia.org/wiki/Bambi",
    "https://en.wikipedia.org/wiki/Saludos_Amigos",
    "https://en.wikipedia.org/wiki/The_Three_Caballeros",
    "https://en.wikipedia.org/wiki/Make_Mine_Music",
    "https://en.wikipedia.org/wiki/Fun_and_Fancy_Free",
    "https://en.wikipedia.org/wiki/Melody_Time",
    "https://en.wikipedia.org/wiki/The_Adventures_of_Ichabod_and_Mr._Toad",
    "https://en.wikipedia.org/wiki/Cinderella_(1950_film)",
    "https://en.wikipedia.org/wiki/Alice_in_Wonderland_(1951_film)",
    "https://en.wikipedia.org/wiki/Peter_Pan_(1953_film)",
    "https://en.wikipedia.org/wiki/Lady_and_the_Tramp",
    "https://en.wikipedia.org/wiki/Sleeping_Beauty_(1959_film)",
    "https://en.wikipedia.org/wiki/The_Little_Mermaid_(1989_film)",
    "https://en.wikipedia.org/wiki/Beauty_and_the_Beast_(1991_film)",
    "https://en.wikipedia.org/wiki/Aladdin_(1992_film)",
    "https://en.wikipedia.org/wiki/The_Lion_King",
    "https://en.wikipedia.org/wiki/Pocahontas_(film)",
    "https://en.wikipedia.org/wiki/The_Hunchback_of_Notre_Dame_(1996_film)",
    "https://en.wikipedia.org/wiki/Hercules_(1997_film)",
    "https://en.wikipedia.org/wiki/Mulan_(film)",
    "https://en.wikipedia.org/wiki/Tarzan_(1999_film)",
    "https://en.wikipedia.org/wiki/The_Emperor%27s_New_Groove",
    "https://en.wikipedia.org/wiki/Lilo_%26_Stitch",
    "https://en.wikipedia.org/wiki/Brother_Bear",
    "https://en.wikipedia.org/wiki/The_Princess_and_the_Frog",
    "https://en.wikipedia.org/wiki/Tangled",
    "https://en.wikipedia.org/wiki/Winnie_the_Pooh_(2011_film)",
    "https://en.wikipedia.org/wiki/Wreck-It_Ralph",
    "https://en.wikipedia.org/wiki/Frozen_(2013_film)",
    "https://en.wikipedia.org/wiki/Big_Hero_6",
    "https://en.wikipedia.org/wiki/Zootopia",
    "https://en.wikipedia.org/wiki/Moana",
    "https://en.wikipedia.org/wiki/Ralph_Breaks_the_Internet",
    "https://en.wikipedia.org/wiki/Frozen_II",
    "https://en.wikipedia.org/wiki/Raya_and_the_Last_Dragon",
    "https://en.wikipedia.org/wiki/Encanto",
    "https://en.wikipedia.org/wiki/Strange_World",
    "https://en.wikipedia.org/wiki/Wish_(2023_film)",
    "https://en.wikipedia.org/wiki/Moana_2",
    "https://en.wikipedia.org/wiki/The_Return_of_Jafar",
    "https://en.wikipedia.org/wiki/Aladdin_and_the_King_of_Thieves",
    "https://en.wikipedia.org/wiki/Beauty_and_the_Beast:_The_Enchanted_Christmas",
    "https://en.wikipedia.org/wiki/Belle%27s_Magical_World",
    "https://en.wikipedia.org/wiki/Pocahontas_II:_Journey_to_a_New_World",
    "https://en.wikipedia.org/wiki/The_Lion_King_II:_Simba%27s_Pride",
    "https://en.wikipedia.org/wiki/Cinderella_II:_Dreams_Come_True",
    "https://en.wikipedia.org/wiki/Cinderella_III:_A_Twist_in_Time",
    "https://en.wikipedia.org/wiki/Bambi_II",
    "https://en.wikipedia.org/wiki/Brother_Bear_2",
    "https://en.wikipedia.org/wiki/The_Fox_and_the_Hound_2",
    "https://en.wikipedia.org/wiki/Pooh%27s_Grand_Adventure:_The_Search_for_Christopher_Robin",
    "https://en.wikipedia.org/wiki/Lilo_%26_Stitch_2:_Stitch_Has_a_Glitch",
    "https://en.wikipedia.org/wiki/Kronk%27s_New_Groove",
    "https://en.wikipedia.org/wiki/Tinker_Bell_(film)",
]

documents= []

for i, doc_url in enumerate(doc_urls, start=1):
    print(f"Loading document {i}/{len(doc_urls)}: {doc_url}")
    response= requests.get(doc_url)
    soup= BeautifulSoup(response.text, 'html.parser')
    text= ' '.join([p.text for p in soup.find_all('p')])
    documents.append(text)

# 2. Split into chunks
chunk_store = {}
chunk_id = 0
for text in documents:
    chunks = split_text(text, size = 500, overlap = 100)
    for chunk in chunks:
        chunk_id += 1
        chunk_store[chunk_id] = chunk

# 3. Embeddings
vector_store = {}
for chunk_id, chunk in chunk_store.items():
    embedding = embedding_model.encode(
        chunk,
        convert_to_tensor = True
    )
    vector_store[chunk_id] = embedding

# 4. Store
# Not implemented

# 5. Retrieve
question = "What is the name of the main character in the movie 'The Lion King'?"

# Question embedding
question_embedding = embedding_model.encode(question, convert_to_tensor = True)

# Comparing the question embedding with each chunk embedding
similarities = {}
for chunk_id, embedding in vector_store.items():
    sim = util.cos_sim(question_embedding, embedding)
    similarities[chunk_id] = sim.item()

# Sorting the chunks based on similarity scores
sorted_chunks = sorted(
    similarities.items(),
    key = lambda x: x[1],
    reverse = True
)

# Selecting the top N chunks according to the similarity scores and max_chunk_num value
# Maximum number of chunks for the context
# 5 * 500 = 2500 ~ tokens
max_chunk_num = 5
context_chunks = []
for chunk_id, score in sorted_chunks[:max_chunk_num]:
    context_chunks.append(chunk_store[chunk_id])

# 6. Prompt
context = "\n\n".join(context_chunks)
prompt =\
    f"Use the context below to answer the question. \n"\
    f"Context: {context} \n"\
    f"Question: {question} \n"\
    f"Assistant:"

# 7. Generate
chat = [
    {"role": "user", "content": prompt},
]
input_text = tokenizer.apply_chat_template(
    chat,
    add_generation_prompt = True,
    tokenize = False
)

input_ids = tokenizer(
    input_text,
    return_tensors = "pt"
).to(model.device).input_ids

output = model.generate(
    input_ids,
    max_new_tokens = 200,
    do_sample = False
)
# Decoding the output with special tokens
generated = tokenizer.decode(output[0], skip_special_tokens = False)

# Extracting the answer from the generated text using special tokens
# from <|im_start|>assistant to <|im_end|>
answer = generated.split("<|im_start|>assistant")[-1].replace("<|im_end|>", "").strip()

print("Prompt:")
print(prompt)

print("=" * 50)

print("Answer:")
print(answer)