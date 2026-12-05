from collections import Counter
import json
from typing import Literal
import pandas as pd
from pydantic import BaseModel,Field,ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser,PydanticOutputParser
from langchain_core.exceptions import OutputParserException
import mock_llm
from llm_client import complete,call_llm,messages

class TicketRecord(BaseModel):
    subscriber_id:str|None=None
    category:Literal["billing","signal","plan_change","cancellation","other"]
    urgency:int=Field(ge=1,le=5)
    wants_refund:bool

def validated(history,parser,check=None):
    """Retry invalid output with the rejected reply and the validation error."""
    failures=[]
    for attempt in range(1,4):
        reply=call_llm(history)
        try:
            record=parser.parse(reply)
            if check:
                check(record)
            return record,attempt,failures
        except (OutputParserException,ValueError) as err:
            failures.append(reply)
            history.extend([dict(role="assistant",content=reply),dict(role="user",content="VALIDATION ERROR: "+str(err))])
    return None,3,failures

if __name__=="__main__":
    data=pd.read_csv("data/raw/tickets.csv")
    readable=data[data.text!="..."].copy()
    examples=pd.read_csv("data/raw/few_shot_examples.csv")
    strong="TICKET CLASSIFIER. You are a support agent. Classify the ticket as billing, signal, plan_change or cancellation. Reply with only the label. Never create new labels."
    few=strong+"\n"+"\n".join(f"Ticket: {x.text}\nLabel: {x.label}" for x in examples.itertuples())
    for name,instruction in [("weak","TICKET CLASSIFIER. Classify the ticket."),("zero_shot",strong),("few_shot",few)]:
        mock_llm.reset()
        prompt=ChatPromptTemplate.from_messages([("system",instruction),("human","{text}")])
        chain=prompt|complete|StrOutputParser()
        readable[name]=[chain.invoke({"text":t}) for t in readable.text]
        correct=readable[name].eq(readable.true_category)
        print(name,"valid, correct, accuracy, retries",readable[name].isin(mock_llm.LABELS).sum(),correct.sum(),correct.mean(),mock_llm._state["calls"]-len(readable))
    print(readable.loc[~correct,["ticket_id","text","true_category","few_shot"]].to_string(index=False))
    readable[["ticket_id","true_category","zero_shot","few_shot"]].to_csv("outputs/ticket_classification.csv",index=False)
    for urgency,category in [("3","billing"),(9,"billing"),(3,"refund")]:
        try:
            print("Parsed urgency",TicketRecord(urgency=urgency,category=category,wants_refund=False).urgency)
        except ValidationError as e:
            print([(error["loc"],error["type"]) for error in e.errors()])
    parser=PydanticOutputParser(pydantic_object=TicketRecord)
    prompt=ChatPromptTemplate.from_messages([("system","TICKET EXTRACTOR. Return JSON. {schema}"),("human","{text}")]).partial(schema=parser.get_format_instructions())
    mock_llm.reset()
    counts=Counter()
    failures=Counter()
    attempts=0
    with open("outputs/ticket_extractions.jsonl","w") as out:
        for row in data.itertuples():
            record,n,bad=validated(messages(prompt.invoke({"text":row.text})),parser)
            attempts+=n
            status="valid" if record else "manual_review"
            counts[status,n]+=1
            if bad:
                try:
                    obj=json.loads(bad[0])
                    failures["urgency outside range" if obj["urgency"]>5 else "invalid category"]+=1
                except ValueError:
                    failures["unreadable" if row.text=="..." else "chatty invalid JSON"]+=1
            if record:
                counts["refund"]+=record.wants_refund
                counts["null ID"]+=record.subscriber_id is None
            print(json.dumps(dict(ticket_id=row.ticket_id,status=status,attempts=n,record=record.model_dump() if record else None)),file=out)
    print(counts,failures,"rate limit retries",mock_llm._state["calls"]-attempts)
