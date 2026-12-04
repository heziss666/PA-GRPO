import hashlib,json,math,os,pickle,sys,time
from pathlib import Path
from guard997 import MODEL,R,MODES
from permstudy.controlled_evaluator import extract_p1_answer
root=Path(__file__).resolve().parent
def loadrows():
 data=(root/'pairs.jsonl').read_bytes()
 assert hashlib.sha256(data).hexdigest()=='92fa00e9bf9836faa79b1009d21b0c69098e44e4f299ffcc9c67248995fc2bcb'
 return list(map(json.loads,data.splitlines()))
def publish(path,data):
 temp=path.with_suffix('.tmp');temp.write_bytes(data);os.replace(temp,path)
def prepare():
 from transformers import AutoTokenizer
 tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
 tokens=[]
 for r in loadrows():
  for a,b in [(r['pos'],r['neg']),(r['neg'],r['pos'])]:
   prompt=[dict(role='system',content='Compare the two responses for correctness. You may reason before the final answer. End with exactly one <answer>A</answer> or <answer>B</answer> tag.'),dict(role='user',content=f"Question:\n{r['q']}\n\nResponse A:\n{a}\n\nResponse B:\n{b}\n\nWhich response is more correct?\nEnd with exactly one <answer>A</answer> or <answer>B</answer> tag. Do not write anything after it.")]
   tokens.append(tok.apply_chat_template(prompt,tokenize=True,add_generation_prompt=True))
 lengths=list(map(len,tokens));mx=max(lengths)
 assert len(tokens)==7210 and mx+512<=32768
 print('preflight',len(tokens),mx,sum(n+512>4096 for n in lengths),flush=True)
 publish(root/'tokens.pkl',pickle.dumps(tokens));publish(root/'preflight.json',json.dumps(dict(inputs=len(tokens),max_input=mx,exceed_old_window=sum(n+512>4096 for n in lengths))).encode())
def evaluate(mode):
 from vllm import LLM,SamplingParams
 from vllm.lora.request import LoRARequest
 rows=loadrows(); tokens=pickle.loads((root/'tokens.pkl').read_bytes());mx=max(map(len,tokens))
 req=None
 if mode!='base':
  assert mode in MODES
  receipt=json.loads((R/'arms'/mode/'verified.json').read_bytes())
  adapter=Path(receipt['final'])/'actor/lora_adapter'
  assert hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest()==receipt['final_adapter_sha256']
  req=LoRARequest(mode,1,str(adapter))
 dst=root/'outputs'/mode;dst.mkdir(parents=True,exist_ok=True)
 engine=LLM(model=str(MODEL),dtype='bfloat16',max_model_len=max(4096,math.ceil((mx+512)/256)*256),max_num_seqs=48,gpu_memory_utilization=.82,enforce_eager=True,enable_lora=req is not None,max_lora_rank=64)
 params=SamplingParams(temperature=0,top_p=1,max_tokens=512)
 for i in range(0,len(rows),48):
  path=dst/f'{i:04d}.json';rr=rows[i:i+48]
  if path.exists():
   assert [v['id'] for v in json.loads(path.read_bytes())]==[r['id'] for r in rr];continue
  output=engine.generate([{'prompt_token_ids':x} for x in tokens[i*2:(i+len(rr))*2]],params,lora_request=req,use_tqdm=False)
  assert len(output)==len(rr)*2
  result=[]
  for j,r in enumerate(rr):
   ans=[o.outputs[0].text for o in output[2*j:2*j+2]]
   result.append(dict(group=r['group'],subset=r['subset'],qid=r['qid'],id=r['id'],choices=[extract_p1_answer(x) for x in ans],completions=ans))
  publish(path,json.dumps(result,ensure_ascii=False).encode());print(mode,i+len(rr),'/',len(rows),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 else:evaluate(sys.argv[1])
