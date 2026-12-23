import unittest, copy
from run_baselines import DenseRetriever, select_context, validate_cases, argument_diagnostics, summarize, measure, digest
from compare import compare

CASE={'checkpoint_id':'x','config_id':'config','conversation_id':'conv','family':'distractors',
      'history':[{'turn_id':'t1','role':'user','content':'Paris'},{'turn_id':'t2','role':'user','content':'Friend likes London'}],
      'query_input':{'query':'Where to go?','query_turn_id':'q','tools':[]},
      'gold':{'contamination_eligible':True,'contaminants':[{'tool':'search','path':['destination'],'value':'London','kind':'third_party'}],
              'updates':[{'tool':'search','path':['destination'],'value':'Paris'}]}}

class Adapter:
    def retrieve_bge(self,c):
        assert 'gold' not in c
        return ['t2']
    def predict(self,q,ctx,arm):
        assert 'gold' not in q and 'history' not in q
        return {'calls':[{'tool':'search','arguments':{'destination':'London' if arm=='RAG-BGE' else 'Paris'}}], 'reader_input_tokens':25}
    def score(self,c,p):
        ok=p['calls'][0]['arguments']['destination']=='Paris'
        return {'strict_success':int(ok),'parameter_f1':float(ok)}

class Test(unittest.TestCase):
    def test_validate_and_no_query(self):
        validate_cases([CASE],full=False)
        c=copy.deepcopy(CASE); c['history'].append({'turn_id':'q','content':'future'})
        with self.assertRaises(ValueError): validate_cases([c],full=False)
        with self.assertRaises(ValueError): validate_cases([CASE],full=True)
    def test_full_history_and_rag(self):
        self.assertEqual([t['turn_id'] for t in select_context('Full-history',CASE,None)],['t1','t2'])
        self.assertEqual([t['turn_id'] for t in select_context('RAG-BGE',CASE,Adapter().retrieve_bge)],['t2'])
        with self.assertRaises(ValueError): select_context('RAG-BGE',CASE,lambda _:['future'])
    def test_dense(self):
        mapping={'Paris':[1,0],'Friend likes London':[0,1],'Where to go?':[2,0]}
        r=DenseRetriever(lambda texts:[mapping[x] for x in texts],1)
        self.assertEqual(r(CASE),['t1']);self.assertEqual(len(r.cache),3)
        self.assertEqual(r(CASE),['t1']);self.assertEqual(len(r.cache),3)
    def test_abstention_and_unknown(self):
        a=argument_diagnostics(CASE['gold'],[])
        self.assertEqual(a['contaminated_checkpoint'],0);self.assertEqual(a['eligible_emitted_calls'],0)
        self.assertEqual(a['valid_update_hits'],0);self.assertEqual(a['valid_update_n'],1)
        self.assertIsNone(argument_diagnostics({},[])['contaminated_checkpoint'])
    def test_wrong_argument_and_pair(self):
        a=measure(CASE,'Full-history',Adapter(),'s');b=measure(CASE,'RAG-BGE',Adapter(),'s')
        self.assertEqual(a['status'],'ok');self.assertEqual(b['status'],'ok')
        self.assertEqual(b['third_party_error'],1);self.assertEqual(a['valid_update_hits'],1)
        self.assertEqual(summarize([b])['contamination_per_emitted_call'],1)
        self.assertEqual(compare([a],[b],100)['by_family']['ALL']['strict_success']['difference_pp'],-100)
        b['common_signature']='different'
        with self.assertRaises(ValueError): compare([a],[b],100)
    def test_nested_paths(self):
        gold={'contamination_eligible':True,'contaminants':[{'tool':'t','path':['items',0,'city'],'value':'Paris','kind':'superseded'}]}
        a=argument_diagnostics(gold,[{'tool':'t','arguments':{'items':[{'city':'Paris'}]}}])
        self.assertEqual(a['superseded_error'],1)

if __name__=='__main__': unittest.main()
