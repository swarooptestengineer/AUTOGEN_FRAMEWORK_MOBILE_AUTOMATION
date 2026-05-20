from groq import Groq

# Initialize the Groq client with hardcoded API key
try:
    client = Groq(api_key="------")  # Replace with your actual API key
except Exception as e:
    print(f"Error initializing Groq client: {e}")
    exit(1)

# Define the prompt
prompt = "Explain the key features of the gpt-oss-20b model in a few sentences."

# Create a chat completion request
try:
    completion = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=1,
        max_completion_tokens=8192,
        top_p=1,
        reasoning_effort="medium",
        stream=True,
        stop=None
    )

    # Stream and print the response
    print("Response:")
    for chunk in completion:
        content = chunk.choices[0].delta.content or ""
        print(content, end="", flush=True)
    print()  # Newline after streaming

except Exception as e:
    print(f"Error during API call: {e}")