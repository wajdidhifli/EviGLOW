"""Locked one-outer-fold smoke of task-trained, episode-ensemble EviGLOW."""
import argparse
import hashlib
import time
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit
from threadpoolctl import threadpool_limits
from eviglow import task_study as legacy
from eviglow import task_evidence as evidence
from eviglow import task_ablation_encoder as trainer
from eviglow.availability_head import fit_head, predict_head, explain_availability_pair, scaled_features
from eviglow.checkpoints import StageStore, array_fingerprint, atomic_json, file_hash
from eviglow.graph import build_training_graph, compute_group_distance_targets, sparsify_similarity_union_topk
from eviglow.heads import compute_evidence_features
from eviglow.provenance import (load_benchmark_dataset, build_table_a_splits, extract_fold_pairs,
    stratified_kfold_pairs, collect_reproducibility_metadata)
from eviglow.table_a import fold_seed_schedule
from eviglow.semantic_study import validation_metrics

PARENT = 'artifacts/table_a_fdataset_sdotfix_seed2026'
OUTPUT = 'artifacts/task_pipeline_fold1_smoke'
ARMS = {'glow_task': 'adapted_landmark_glow_lambda5', 'walk_task': 'shared_walk_only_lambda0'}


def episode_partitions(train_pairs, train_labels, test_pairs, *, seed):
    folds = stratified_kfold_pairs(train_pairs, train_labels, n_splits=3, seed=seed)
    coverage = np.zeros(len(train_pairs), np.int8); result = []
    forbidden = set(map(tuple, test_pairs))
    if forbidden.intersection(map(tuple, train_pairs)):
        raise ValueError('Outer train/test overlap')
    for tr, va in folds:
        if set(tr).intersection(va) or len(tr)+len(va) != len(train_pairs):
            raise ValueError('Episode train/query partition invalid')
        coverage[va] += 1
        support = train_pairs[tr][train_labels[tr] == 1]
        if set(map(tuple, support)).intersection(map(tuple, train_pairs[va])):
            raise ValueError('Support/query overlap')
        result.append((support, train_pairs[va], train_labels[va]))
    if not np.all(coverage == 1):
        raise ValueError('Episode queries must cover outer training exactly once')
    return result


def prepare(root):
    """Read-only verification; cached arrays are loaded episode by episode later."""
    manifest = legacy.read(root/PARENT/'run_manifest.json'); cfg = manifest['identity']['config']
    # Later accepted development sources contain the current metrics input guards.
    accepted = legacy.read(root/'artifacts/task_initialization_stage3b/run_manifest.json')
    if not legacy.read(root/'artifacts/task_initialization_stage3b/results.json')['complete']:
        raise ValueError('Completed Stage 3B required')
    for path, digest in accepted['identity']['sources'].items():
        if file_hash(root/path) != digest:
            raise ValueError(f'Accepted source changed: {path}')
    for path, digest in manifest['identity']['training_source_sha256'].items():
        if path.startswith('sensitivity_helpers/'):
            import inspect
            from eviglow import sensitivity
            actual = hashlib.sha256(inspect.getsource(getattr(sensitivity,Path(path).stem)).encode()).hexdigest()
        elif path == 'reference_source/GLOW.py':
            actual = hashlib.sha256(manifest['training_source_snapshot'][path].encode()).hexdigest()
        else:
            actual = file_hash(root/path)
        if path != 'eviglow/metrics.py' and actual != digest:
            raise ValueError(f'Parent training source changed: {path}')
    from eviglow.gensim_check import assert_word2vec_backend
    if assert_word2vec_backend() != manifest['identity']['word2vec_backend']:
        raise ValueError('Parent backend changed')
    versions = collect_reproducibility_metadata(root)['package_versions']
    if versions != accepted['identity']['package_versions']:
        raise ValueError('Accepted runtime changed')
    data = load_benchmark_dataset('Fdataset', root/'data', verify_mondo=False)
    if data.provenance['sha256'] != manifest['identity']['dataset']['sha256']:
        raise ValueError('Parent data changed')
    splits = build_table_a_splits(data.didr, n_folds=10, seed=int(cfg['seed']))
    if array_fingerprint(splits['fold_matrix']) != manifest['identity']['fold_assignment']:
        raise ValueError('Parent fold assignment changed')
    outer = extract_fold_pairs(data.didr, splits['fold_matrix'], 0)
    schedule = fold_seed_schedule(cfg, 0)
    parts = episode_partitions(outer['train_pairs'], outer['train_labels'], outer['test_pairs'], seed=schedule['head_seed'])
    parent = StageStore(root/PARENT, manifest['identity'])
    points = []
    edges = (sparsify_similarity_union_topk(data.disease_sim,k=int(cfg['sparsify_k'])),
             sparsify_similarity_union_topk(data.drug_sim,k=int(cfg['sparsify_k'])))
    for e, (support, queries, labels) in enumerate(parts):
        part = f'outer_cf_{e}'; base = schedule['seed_name']
        graph = build_training_graph(data.n_diseases,data.n_drugs,support,*edges,eps_min=float(cfg['eps_min_weight']))
        warm_key = f'warm_starts/{base}/weighted/{part}'
        (ws, _), wi = legacy.load(parent,warm_key)
        walk = graph['walk_csr']
        expected = {'stage_seed':schedule['stage_seeds'][part], 'reference':False,
            'graph_indptr':array_fingerprint(walk.indptr), 'graph_indices':array_fingerprint(walk.indices),
            'graph_weights':array_fingerprint(walk.data)}
        if wi != expected:
            raise ValueError('Episode walk graph or seed mismatch')
        states = {}; inputs = {}; infos = {}
        for arm, tag in ARMS.items():
            key = f'fits/{base}/{tag}/{part}'
            (state, info), inp = legacy.load(parent,key)
            if inp['training_positives'] != array_fingerprint(support) or info['training_positives_signature'] != array_fingerprint(support):
                raise ValueError('Episode support mismatch')
            if inp['stage_seed'] != schedule['stage_seeds'][part] or inp['warm_start'] != {k:array_fingerprint(v) for k,v in ws.items()}:
                raise ValueError('Episode warm-start mismatch')
            if inp['lambda_struct'] != (5. if arm=='glow_task' else 0.):
                raise ValueError('Initialization structural weight mismatch')
            if set(state) != {'Z','C'} or any(v.shape != (data.n_diseases+data.n_drugs,int(cfg['embedding_dim_d'])) for v in state.values()):
                raise ValueError('Canonical state shape mismatch')
            states[arm] = key; inputs[arm] = inp; infos[arm] = info
        for key in ('joint_epochs','steps_per_epoch'):
            if infos['glow_task'][key] != infos['walk_task'][key]:
                raise ValueError('Initialization budget mismatch')
        groups = [np.asarray(g,np.int64) for g in inputs['glow_task']['groups']]
        if not all(len(g)==1 for g in groups):
            raise ValueError('Expected individual GLOW landmarks')
        D, _ = compute_group_distance_targets(graph['dist_csr'],groups,unreach_penalty=float(cfg['unreach_penalty']))
        if array_fingerprint(D) != inputs['glow_task']['distances']:
            raise ValueError('Structural target mismatch')
        points.append(dict(episode=e,support=support,queries=queries,labels=labels,groups=groups,D=D,
            state_keys=states,warm_key=warm_key,seed=int(schedule['stage_seeds'][part])))
    return data, outer, points, cfg, parent, manifest, splits


def calibrate_episode(initial, head, support, queries, labels, ws, groups, D, *, nd, cfg, seed):
    """Exactly the original training-only calibration sample and 5-KL norm rule."""
    Z,C = (torch.tensor(initial[k],dtype=torch.float32) for k in ('Z','C'))
    theta = torch.tensor([head['b'],head['alpha'],head['beta']],dtype=torch.float32)
    ids = np.random.default_rng(seed+88881).choice(len(queries),size=min(int(cfg['monitor_sample_size']),len(queries)),replace=False)
    batch = evidence._build_monitoring_batch(ws['centers'],ws['contexts'],ws['noise'],sample_size=int(cfg['monitor_sample_size']),
        negative=int(cfg['w2v_negative']),seed=seed+99991,device=torch.device('cpu'))
    _, info = evidence.calibrate(Z,C,theta,evidence.reference_index(nd,len(Z)-nd,support),
        torch.tensor(queries[ids],dtype=torch.long),torch.tensor(labels[ids],dtype=torch.float32),batch,
        [torch.tensor(g,dtype=torch.long) for g in groups],torch.tensor(evidence.normalize_graph_distances_asym(D)),float(cfg['evidence_head_lambda']))
    return info


def predict_episode(state, head, support, queries, nd):
    f = compute_evidence_features(state['Z'],nd,support,queries,aggregations=('top3',))['top3']
    logits, probs = predict_head(head,f)
    ids = np.linspace(0,len(queries)-1,min(1024,len(queries)),dtype=int)
    with torch.no_grad():
        tf = evidence.features(torch.tensor(state['Z'],dtype=torch.float32),
            evidence.reference_index(nd,len(state['Z'])-nd,support),torch.tensor(queries[ids],dtype=torch.long)).numpy()
    difference = float(np.max(abs(head['b']+tf.astype(np.float64)@np.array([head['alpha'],head['beta']])-logits[ids])))
    if difference > 2e-5:
        raise AssertionError('Episode inference feature parity failed')
    return logits, probs, difference


def mean_logits(vectors):
    a = np.asarray(vectors,dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != 3 or a.shape[1] == 0 or not np.isfinite(a).all():
        raise ValueError('Exactly three finite matching episode logit vectors required')
    logits = a.mean(axis=0)
    return logits, expit(logits)


def aggregate_explanations(episodes):
    if len(episodes) != 3:
        raise ValueError('Exactly three episode explanations required')
    baseline = sum(ex['baseline_intercept_b'] for ex in episodes)/3.
    grouped = {}
    for e,ex in enumerate(episodes):
        for channel,field,idfield in (('disease','supporting_diseases','disease_id'),('drug','supporting_drugs','drug_id')):
            for entity in ex[field]:
                key = (channel,entity[idfield])
                record = grouped.setdefault(key,{'channel':channel,'entity_id':entity[idfield],'logit_contribution':0.,'episode_provenance':[]})
                contribution = entity['logit_contribution']/3.
                record['logit_contribution'] += contribution
                record['episode_provenance'].append({'episode':e,'availability_factor':ex['availability_factor'],
                    'weighted_logit_contribution':contribution, 'episode_entity':entity})
    logit = sum(ex['predicted_logit'] for ex in episodes)/3.
    reconstructed = baseline+sum(r['logit_contribution'] for r in grouped.values())
    if abs(logit-reconstructed)>1e-9:
        raise AssertionError('Ensemble named evidence does not reconstruct mean logit')
    return {'aggregation':'mean_episode_logits_then_sigmoid','baseline_intercept_b':baseline,
        'predicted_logit':logit,'predicted_probability':float(expit(logit)),
        'supporting_entities':list(grouped.values()),'episodes':episodes,'reconstruction_error':abs(logit-reconstructed)}


def predict_saved_ensemble(store, episode_keys, queries, nd):
    vectors = []
    for key in episode_keys:
        (state, info), _ = legacy.load(store,key)
        head = legacy.head_from_theta(state['theta'],info['head_penalty_lambda'])
        f = compute_evidence_features(state['Z'],nd,state['support'],queries,aggregations=('top3',))['top3']
        vectors.append(predict_head(head,f)[0])
    return mean_logits(vectors)


def ensemble_examples(store, episode_keys, queries, data, expected_logits):
    # First candidate for each combination of per-episode availability counts, no labels/scores used.
    models = []; patterns=[]
    for key in episode_keys:
        (state,info), _ = legacy.load(store,key)
        head = legacy.head_from_theta(state['theta'],info['head_penalty_lambda'])
        f = compute_evidence_features(state['Z'],data.n_diseases,state['support'],queries,aggregations=('top3',))['top3']
        patterns.append((~f['empty_disease']).astype(int)+ (~f['empty_drug']).astype(int))
        models.append((state,head))
    _, indices = np.unique(np.column_stack(patterns),axis=0,return_index=True)
    result=[]
    for i in sorted(indices):
        d,r = map(int,queries[i]); episodes=[]
        for state,head in models:
            episodes.append(explain_availability_pair(state['Z'],data.n_diseases,state['support'],d,r,'top3',head,
                mode='available_rescaled',disease_ids=data.disease_ids,disease_names=data.disease_names,
                drug_ids=data.drug_ids,drug_names=data.drug_names,disease_sim=data.disease_sim,drug_sim=data.drug_sim,
                disease_mapping_status=['not_used_in_task_pipeline']*data.n_diseases,mondo_ids=[None]*data.n_diseases))
        ex=aggregate_explanations(episodes)
        if abs(ex['predicted_logit']-expected_logits[i])>1e-9:
            raise AssertionError('Ensemble explanation differs from saved inference')
        ex.update(disease_idx=d,drug_idx=r,query_index=int(i));result.append(ex)
    return result


def run_episodes(store,data,points,cfg,parent,test_pairs):
    """Training/inference route intentionally accepts no outer-test labels."""
    keys={arm:[] for arm in ARMS}; records=[]; vectors={arm:[] for arm in ARMS}
    for p in points:
        e=p['episode']; support=p['support']; q=p['queries']; y=p['labels']
        (ws,_),_=legacy.load(parent,p['warm_key'])
        heads={}; initial={}
        for arm in ARMS:
            (initial[arm],_),_=legacy.load(parent,p['state_keys'][arm])
            signature={'initial':{k:array_fingerprint(v) for k,v in initial[arm].items()},'support':array_fingerprint(support),
                'queries':array_fingerprint(q),'labels':array_fingerprint(y),'head_penalty':cfg['evidence_head_lambda']}
            key=f'initial_heads/episode{e}/{arm}';cached=store.load(key,signature)
            if cached is None:
                f=compute_evidence_features(initial[arm]['Z'],data.n_diseases,support,q,aggregations=('top3',))['top3']
                head=fit_head(f,y,'available_rescaled',lambda_head=float(cfg['evidence_head_lambda']))
                store.save(key,signature,{}, {'head':head})
            else: head=cached[1]['head']
            heads[arm]=head
        calinputs={'initial':array_fingerprint(initial['glow_task']['Z']),'head':heads['glow_task'],
            'support':array_fingerprint(support),'queries':array_fingerprint(q),'labels':array_fingerprint(y),
            'seed':p['seed'],'D':array_fingerprint(p['D'])}
        calkey=f'calibrations/episode{e}';cached=store.load(calkey,calinputs)
        if cached is None:
            calibration=calibrate_episode(initial['glow_task'],heads['glow_task'],support,q,y,ws,p['groups'],p['D'],
                nd=data.n_diseases,cfg=cfg,seed=p['seed'])
            store.save(calkey,calinputs,{},calibration)
        else:calibration=cached[1]
        for arm in ARMS:
            signature={**calinputs,'arm':arm,'initial':{k:array_fingerprint(v) for k,v in initial[arm].items()},'head':heads[arm],
                'calibration':calibration,'landmark_weight':0.}
            key=f'fits/episode{e}/{arm}';cached=store.load(key,signature)
            if cached is None:
                start=time.perf_counter()
                state,info=trainer.train(initial[arm],heads[arm],support,q,y,ws,p['groups'],p['D'],n_diseases=data.n_diseases,
                    cfg=cfg,seed=p['seed'],fixed_calibration=calibration,landmark_weight=0.)
                info.update(fit_wall_s=time.perf_counter()-start,head_penalty_lambda=float(cfg['evidence_head_lambda']))
                store.save(key,signature,{**state,'support':support},info)
                print(f'[task-pipeline] committed episode {e}/{arm}',flush=True)
            else:state,info=cached
            keys[arm].append(key)
            head=legacy.head_from_theta(state['theta'],cfg['evidence_head_lambda'])
            predkey=f'episode_predictions/episode{e}/{arm}'
            predinputs={'fit_key':key,'state':{k:array_fingerprint(state[k]) for k in ('Z','theta')},'queries':array_fingerprint(test_pairs)}
            cached=store.load(predkey,predinputs)
            if cached is None:
                logits,probs,error=predict_episode(state,head,support,test_pairs,data.n_diseases)
                record={'episode':e,'arm':arm,'feature_logit_parity_error':error,'fit_info':info}
                store.save(predkey,predinputs,{'logits':logits,'probs':probs},record)
            else:arrays,record=cached;logits=arrays['logits']
            records.append(record);vectors[arm].append(logits)
    predictions={}
    for arm in ARMS:
        logits,probs=mean_logits(vectors[arm]); reloaded=predict_saved_ensemble(store,keys[arm],test_pairs,data.n_diseases)
        if not np.array_equal(logits,reloaded[0]) or not np.array_equal(probs,reloaded[1]):
            raise AssertionError('Saved ensemble reload differs from inference')
        examples=ensemble_examples(store,keys[arm],test_pairs,data,logits)
        atomic_json(store.root/'explanations'/f'{arm}.json',examples)
        inputs={'episode_fit_keys':keys[arm],'queries':array_fingerprint(test_pairs),'aggregation':'mean_logits_then_sigmoid'}
        arrays={'pairs':test_pairs,'logits':logits,'probs':probs}
        if store.load(f'ensemble/{arm}',inputs) is None:
            store.save(f'ensemble/{arm}',inputs,arrays,{'episode_fit_keys':keys[arm],'explanation_examples':len(examples),'reload_max_error':0.})
        predictions[arm]=arrays
    return predictions,records


def write_report(out):
    result=legacy.read(out/'results.json')
    lines=['# Task pipeline: fold 1 smoke','',
        'One exposed outer fold, one seed, three episode logits averaged before sigmoid. Six fine-tunes and six initial head fits; zero Word2Vec or initialization fits.',
        '','| Arm | Partial ranking AUPR | Pooled AP | Macro AP | Brier |','| --- | ---: | ---: | ---: | ---: |']
    for arm,r in result['diagnostics'].items():
        m=r['metrics'];lines.append(f"| {arm} | {m['partial_ranking_aupr']:.6f} | {m['validation_pooled_ap']:.6f} | {r['heldout_candidates_only_retrieval']['all']['macro_ap']:.6f} | {m['brier']:.6f} |")
    lines+=['','Engineering smoke only: partial fold candidates are not full Table A. All Fdataset folds have prior development exposure. No tuning, significance or BNNR superiority claim. Stop for supervisor review.','']
    (out/'report.md').write_text('\n'.join(lines))
    atomic_json(out/'report_provenance.json',{'results_sha256':file_hash(out/'results.json'),'report_source_sha256':file_hash(Path(__file__)),'training_artifacts_modified':False})


def run(root,out,preflight=False):
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        data,outer,points,cfg,parent,manifest,splits=prepare(root)
        if preflight:
            return {'preflight_passed':True,'verified_initializations':6,'verified_walk_caches':3,'new_fits':0,'output_directory_created':False}
        sources={p.relative_to(root).as_posix():file_hash(p) for p in sorted((root/'eviglow').glob('*.py'))}
        identity={'study':'task_pipeline_fold1_smoke_v1','parent_run':manifest['run_id'],'parent_manifest_sha256':file_hash(root/PARENT/'run_manifest.json'),
            'sources':sources,'config':cfg,'outer_fold':0,'fold_assignment':array_fingerprint(splits['fold_matrix']),
            'aggregation':'mean_logits_then_sigmoid','gamma_rule':'GLOW_initial_gradient_norm_SGNS_plus_5KL_ratio_0.1_shared_between_arms',
            'package_versions':collect_reproducibility_metadata(root)['package_versions']}
        store=StageStore(out,identity,source_snapshot={p:(root/p).read_text() for p in sources})
        with store.exclusive():
            start=time.perf_counter()
            predictions,records=run_episodes(store,data,points,cfg,parent,outer['test_pairs'])
            # Test labels are accessed only after all six selected models and ensemble predictions are committed.
            split={'tune_train_pairs':outer['train_pairs'],'tune_train_labels':outer['train_labels'],
                'tune_val_pairs':outer['test_pairs'],'tune_val_labels':outer['test_labels']}
            diagnostics={}
            for arm,arrays in predictions.items():
                (state,_),_=legacy.load(store,f'fits/episode0/{arm}')
                features=compute_evidence_features(state['Z'],data.n_diseases,state['support'],outer['test_pairs'],aggregations=('top3',))['top3']
                diagnostics[arm]=validation_metrics(data,split,arrays['probs'],features)
                diagnostics[arm].pop('availability_strata',None)  # Availability belongs to each episode, not the ensemble.
            result={'complete':True,'run_id':store.run_id,'planned_task_fits':6,'planned_initial_head_fits':6,
                'word2vec_fits':0,'initialization_fits':0,'outer_fold':0,'outer_predictions':len(outer['test_pairs']),
                'diagnostics':diagnostics,'availability_strata_definition':'omitted_for_ensemble; inspect per_episode_explanations',
                'degree_strata_definition':'all_outer_training_positive_indications','records':records,'last_invocation_wall_s':time.perf_counter()-start}
            atomic_json(out/'results.json',result);write_report(out)
            return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo-root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--outdir',type=Path)
    g=p.add_mutually_exclusive_group()
    for flag in ('plan','preflight','report-only'):g.add_argument('--'+flag,action='store_true')
    a=p.parse_args();out=a.outdir or a.repo_root/OUTPUT
    if a.plan:print({'outer_folds':[1],'episodes':3,'arms':list(ARMS),'new_fine_tunes':6,'new_initial_heads':6,'new_initializations':0,'new_Word2Vec':0,'output':str(out)})
    elif a.preflight:print(run(a.repo_root,out,True))
    elif a.report_only:write_report(out)
    else:run(a.repo_root,out)


if __name__=='__main__':main()
