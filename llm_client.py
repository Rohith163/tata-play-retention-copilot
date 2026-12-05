import os
import time
import warnings
import mock_llm

BASE_DELAY=.05

def call_llm(messages, temperature=0.0, max_tokens=300):
    """Return one completion, retrying rate limits up to three times."""
    post=mock_llm.post
    key="offline"
    url=mock_llm.URL
    options={}
    if os.getenv("LLM_MODE")=="live":
        import requests
        key=os.environ["LLM_API_KEY"]
        url=os.getenv("LLM_URL",url)
        post=requests.post
        options["timeout"]=30
    headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"}
    payload=dict(model="openai/gpt-4o-mini",messages=messages,temperature=temperature,max_tokens=max_tokens)
    for attempt in range(4):
        response=post(url,headers=headers,json=payload,**options)
        if response.status_code==429 and attempt<3:
            time.sleep(BASE_DELAY*2**attempt)
            continue
        if response.status_code!=200:
            raise RuntimeError(f"Chat request failed with HTTP {response.status_code}")
        choice=response.json()["choices"][0]
        if choice["finish_reason"]=="length":
            warnings.warn("Completion truncated at the token limit")
        return choice["message"]["content"]

def messages(value):
    """Translate LangChain message roles into API roles."""
    roles={"system":"system","human":"user","ai":"assistant"}
    return [dict(role=roles[m.type],content=m.content) for m in value.to_messages()]

def complete(value):
    """Adapt a formatted LangChain prompt to the chat client."""
    return call_llm(messages(value))

if __name__=="__main__":
    prompt=[dict(role="user",content="What is my name?")]
    payload=dict(model="openai/gpt-4o-mini",messages=prompt,max_tokens=3)
    for url,headers in [(mock_llm.URL,{}),("wrong",{}),(mock_llm.URL,{"Authorization":"Bearer offline"})]:
        mock_llm.reset()
        response=mock_llm.post(url,headers=headers,json=payload)
        print(response.status_code,response.json())
    for history in ([],[dict(role="user",content="My name is Asha."),dict(role="assistant",content="Hello Asha.")]):
        mock_llm.reset()
        print(call_llm(history+prompt))
    mock_llm.reset()
    for i in range(30):
        call_llm(prompt)
    print("Total requests and recovered rate limits",mock_llm._state["calls"],mock_llm._state["calls"]-30)
