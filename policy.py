from functools import lru_cache
from pathlib import Path
import re
import chromadb
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
import pandas as pd
import mock_llm
from llm_client import call_llm

FALLBACK="I don't have enough information to answer that."
THRESHOLD=.32

def chunk_text(text,size=400,overlap=60):
    """Slice overlapping windows while each new start contributes fresh text."""
    if not 0<=overlap<size:
        raise ValueError("Require 0 <= overlap < size")
    return [text[i:i+size] for i in range(0,len(text)-overlap,size-overlap)]

@lru_cache
def collection(size,overlap):
    """Index the five policies with MiniLM and explicit cosine distance."""
    client=chromadb.Client()
    col=client.get_or_create_collection(f"policies-{size}-{overlap}",embedding_function=ONNXMiniLM_L6_V2(),metadata={"hnsw:space":"cosine"})
    docs,ids,meta=[],[],[]
    for path in sorted(Path("data/policies").glob("*.txt")):
        for i,chunk in enumerate(chunk_text(path.read_text(),size,overlap)):
            docs.append(chunk)
            meta.append(dict(source=path.name,chunk=i))
            ids.append(f"{path.stem}-{i}")
    col.upsert(documents=docs,ids=ids,metadatas=meta)
    return col

@lru_cache
def retrieve(query,k=3,size=400,overlap=60):
    """Return the closest source names, cosine similarities and chunks."""
    result=collection(size,overlap).query(query_texts=[query],n_results=k)
    return [(m["source"],1-d,t) for m,d,t in zip(result["metadatas"][0],result["distances"][0],result["documents"][0])]

def context(hits):
    """Render retrieved chunks with their policy filenames."""
    return "\n\n".join(f"[{source}]\n{text}" for source,_,text in hits)

def answer(question,size=400,overlap=60,threshold=THRESHOLD,grounded=True):
    """Reject weak matches before calling the model and return source filenames."""
    hits=retrieve(question,3,size,overlap)
    if grounded and hits[0][1]<threshold:
        return FALLBACK,[]
    system="POLICY ASSISTANT. Answer using only the context below. Say you do not have enough information otherwise." if grounded else "POLICY ASSISTANT. Answer the question."
    return call_llm([dict(role="system",content=system),dict(role="user",content=f"CONTEXT:\n{context(hits)}\nQUESTION:\n{question}")]),[h[0] for h in hits]

def words(text):
    """Build the keyword baseline vocabulary."""
    return set(re.findall("[a-z]+",text.lower()))-mock_llm.STOP

if __name__=="__main__":
    questions=pd.read_csv("data/raw/policy_eval.csv").fillna("")
    files={p.name:words(p.read_text()) for p in sorted(Path("data/policies").glob("*.txt"))}
    for size,overlap in [(400,60),(200,30)]:
        mock_llm.reset()
        rows=[]
        facts=correct=baseline=0
        for row in questions.itertuples():
            hits=retrieve(row.question,3,size,overlap)
            response,_=answer(row.question,size,overlap)
            raw,_=answer(row.question,size,overlap,grounded=False)
            if row.expected_file:
                fact=row.expected_fact.lower()
                facts+=any(fact in h[2].lower() for h in hits)
                correct+=fact in response.lower()
                baseline+=max(files,key=lambda f:len(files[f]&words(row.question)))==row.expected_file
            rows.append(dict(question=row.question,expected_file=row.expected_file,top1_source=hits[0][0],top1_similarity=hits[0][1],hit_at_3=row.expected_file in [h[0] for h in hits],grounded_answer=response,ungrounded_answer=raw))
        df=pd.DataFrame(rows)
        known=df[df.expected_file!=""]
        unknown=df[df.expected_file==""]
        print("Window",size,"chunks",collection(size,overlap).count(),"facts in chunks / answers",facts,correct)
        if size==400:
            df.to_csv("outputs/rag_eval.csv",index=False)
            print("Chunks per file",{p.name:len(chunk_text(p.read_text())) for p in sorted(Path("data/policies").glob("*.txt"))})
            print("Top 3 / top 1 / keyword hits",known.hit_at_3.sum(),known.expected_file.eq(known.top1_source).sum(),baseline)
            print("Answerable min/mean/max",known.top1_similarity.agg(["min","mean","max"]).to_dict())
            print(unknown[["question","top1_similarity"]].to_string(index=False))
            print("Gap",known.top1_similarity.min()-unknown.top1_similarity.max(),"fallbacks",unknown.grounded_answer.eq(FALLBACK).sum(),"ungrounded unique answers",df.ungrounded_answer.unique())
