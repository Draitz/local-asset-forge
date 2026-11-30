"""Offline FEATURE tests: resolver, topology-safe controlled matting, read-only plan."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageChops, ImageDraw

import background_strategy as strategy
import controlled_background as controlled
import edge_preserve as edge
import finalize_asset as finalizer
import test_finalize_asset as existing_finalization


def icon(background="white"):
    source=Image.new("RGB",(96,96),background)
    draw=ImageDraw.Draw(source)
    draw.rectangle((20,20,75,75),fill=(40,35,30))
    draw.rectangle((24,24,71,71),fill="white")
    draw.rectangle((40,40,55,55),fill=(70,180,220))
    # An explicitly mixed, exterior-facing AA pixel next to secure dark outline.
    source.putpixel((19,40),(210,208,207))
    return source


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.guards=[]
        for name in ("urllib.request.urlopen","subprocess.run","comfy_executor.queue_prompt",
                     "comfy_executor.provision_image","image_visual_qc.call_vision_json"):
            guard=patch(name,side_effect=AssertionError("No models or transport"))
            self.guards.append(guard.start()); self.addCleanup(guard.stop)
        temp=tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.root=Path(temp.name); self.path=self.root/'source.png'; icon().save(self.path)

    def tearDown(self):
        for guard in self.guards: guard.assert_not_called()


class ControlledTests(OfflineTests):
    def test_white_and_colored_uniform_background_applicable(self):
        for bg in ("white",(30,190,50),(15,20,35)):
            source=icon(bg); final,meta,masks=controlled.matte_controlled(source)
            self.assertEqual(meta['applicability'],'APPLICABLE')
            self.assertEqual(final.getpixel((0,0))[3],0)
            self.assertEqual(final.getpixel((30,30))[3],255)
            self.assertGreater(meta['border_connected_background_fraction'],.5)

    def test_heterogeneous_border_not_applicable(self):
        source=icon(); ImageDraw.Draw(source).rectangle((0,0,47,5),fill="black")
        final,meta,_=controlled.matte_controlled(source)
        self.assertIsNone(final); self.assertEqual(meta['status'],'NOT_APPLICABLE')
        self.assertIn('variance',str(meta))

    def test_internal_whites_dark_outline_and_exterior_flood(self):
        source=icon(); final,meta,masks=controlled.matte_controlled(source)
        for xy in ((30,30),(65,65)):
            self.assertEqual(final.getpixel(xy),(255,255,255,255))
        for xy in ((20,40),(74,40),(40,20),(40,74)):
            self.assertEqual(final.getpixel(xy),(*source.getpixel(xy),255))
        self.assertEqual(final.getpixel((10,10))[3],0)
        self.assertEqual(masks['removed_background'].getpixel((30,30)),0)

    def test_small_anti_alias_gap_cannot_flood_white_interior(self):
        source=icon()
        for y in range(20,24): source.putpixel((47,y),(255,255,255))
        final,meta,_=controlled.matte_controlled(source)
        self.assertEqual(final.getpixel((47,30))[3],255)
        self.assertGreater(meta['gap_barrier_pixels'],0)
        self.assertIsNone(edge.transparent_holes(final.getchannel('A')).getbbox())

    def test_soft_alpha_and_bounded_rgb_changes_only_in_soft_zone(self):
        source=icon(); original=source.tobytes()
        final,meta,masks=controlled.matte_controlled(source)
        self.assertGreater(meta['soft_alpha_pixels'],0)
        self.assertTrue(0<final.getpixel((19,40))[3]<255)
        self.assertEqual(original,source.tobytes())
        for a,b,z in zip(source.get_flattened_data(),final.get_flattened_data(),masks['soft_zone'].tobytes()):
            if a!=b[:3]: self.assertTrue(z); self.assertTrue(0<b[3]<255)
        self.assertEqual(final.getpixel((40,40)),(*source.getpixel((40,40)),255))
        self.assertEqual(meta['alpha_holes'],0)

    def test_no_unmix_preserves_all_source_rgb(self):
        source=icon()
        final,_,_=controlled.matte_controlled(source,controlled.ControlledConfig(decontaminate_edges=False))
        self.assertEqual(source.tobytes(),final.convert('RGB').tobytes())

    def test_glass_risk_is_review_not_automatic_semantic_fallback(self):
        final,meta,_=controlled.matte_controlled(icon(),transparency_risk='translucent_subject')
        self.assertEqual(meta['status'],'REVIEW'); self.assertEqual(meta['execution_status'],'SUCCEEDED')
        self.assertFalse(meta['automatic_human_approval'])

    def test_existing_alpha_empty_canvas_and_invalid_configs(self):
        source=icon().convert('RGBA'); source.putalpha(0)
        self.assertIsNone(controlled.matte_controlled(source)[0])
        self.assertIsNone(controlled.matte_controlled(Image.new('RGB',(96,96),'white'))[0])
        for config in (controlled.ControlledConfig(gap_radius=True),
                       controlled.ControlledConfig(minimum_border_inliers=float('nan'))):
            with self.assertRaises(ValueError): controlled.matte_controlled(icon(),config)

    def test_reproducible_png_roundtrip_and_no_new_holes(self):
        source=icon(); first,ma,_=controlled.matte_controlled(source); second,mb,_=controlled.matte_controlled(source)
        self.assertEqual((first.tobytes(),ma),(second.tobytes(),mb))
        p=self.root/'final.png'; first.save(p)
        with Image.open(p) as reloaded: self.assertEqual(first.tobytes(),reloaded.tobytes())
        self.assertIsNone(edge.transparent_holes(first.getchannel('A'),0).getbbox())


class ResolverTests(OfflineTests):
    def resolve(self,**kw):
        return strategy.resolve_background_strategy(self.path,desired_background='transparent',**kw)

    def test_useful_actual_rgba_is_reused_without_false_native_claim(self):
        rgba=Image.new('RGBA',(96,96)); ImageDraw.Draw(rgba).rectangle((20,20,75,75),fill='blue'); rgba.save(self.path)
        result=self.resolve(workflow={'background_capabilities':{'output_channels':'RGB','native_alpha_supported':False}})
        self.assertEqual(result['strategy_id'],'native_alpha')
        self.assertFalse(result['native_generation_verified'])
        self.assertEqual(result['alpha_method'],'preserve_existing_alpha')
        self.assertTrue(result['warnings'])

    def test_declared_native_capability_still_requires_actual_alpha(self):
        recipe={'background_capabilities':{'output_channels':'RGBA','native_alpha_supported':True}}
        self.assertIsNone(self.resolve(recipe=recipe)['strategy_id'])
        icon().convert('RGBA').save(self.path)
        self.assertIsNone(self.resolve(recipe=recipe)['strategy_id'])

    def test_empty_or_bad_existing_alpha_requires_review(self):
        im=icon().convert('RGBA'); im.putalpha(0); im.save(self.path)
        self.assertEqual(self.resolve()['status'],'REVIEW')
        self.assertIsNone(self.resolve()['strategy_id'])

    def test_native_recipe_cannot_contradict_rgb_workflow(self):
        with self.assertRaises(ValueError):
            self.resolve(recipe={'background_capabilities':{'native_alpha_supported':True}},
                         workflow={'background_capabilities':{'output_channels':'RGB','native_alpha_supported':False}})

    def test_controlled_requires_intent_and_evidence_not_just_icon_name(self):
        asset={'id':'generic','classification':{'asset_type':'inventory_icon'}}
        self.assertIsNone(self.resolve(asset_type=asset)['strategy_id'])
        result=self.resolve(asset_type=asset,background_context='controlled_solid')
        self.assertEqual(result['strategy_id'],'controlled_solid')
        self.assertEqual(result['estimated_background'],[255,255,255])

    def test_none_respects_explicit_and_asset_intent(self):
        for asset,desired in ((None,'retain'),({'background_policy':{'desired_background':'retain'}},None)):
            result=strategy.resolve_background_strategy(self.path,asset_type=asset,desired_background=desired)
            self.assertEqual(result['strategy_id'],'none')

    def test_birefnet_retained_for_complex_declared_background(self):
        result=self.resolve(background_context='complex')
        self.assertEqual(result['strategy_id'],'semantic_removal'); self.assertEqual(result['alpha_method'],'BiRefNet')
        self.assertIsNone(self.resolve(background_context='complex',semantic_available=False)['strategy_id'])

    def test_heterogeneous_controlled_needs_explicit_fallback(self):
        im=icon(); ImageDraw.Draw(im).rectangle((0,0,47,5),fill='black'); im.save(self.path)
        self.assertIsNone(self.resolve(background_context='controlled_solid')['strategy_id'])
        result=self.resolve(background_context='controlled_solid',recipe={'background_capabilities':{'fallback_method':'semantic_removal'}})
        self.assertEqual(result['strategy_id'],'semantic_removal'); self.assertTrue(result['fallback_reason'])

    def test_glass_does_not_override_controlled_strategy(self):
        result=self.resolve(background_context='controlled_solid',transparency_risk='translucent_subject')
        self.assertEqual(result['strategy_id'],'controlled_solid')
        self.assertEqual(result['validation_recommendation'],'REVIEW')

    def test_legacy_and_registered_recipes_no_mutation(self):
        recipe={'recipe_id':'legacy','settings':{'steps':30}}; old=copy.deepcopy(recipe)
        self.assertIsNone(self.resolve(recipe=recipe)['strategy_id'])
        self.assertEqual(self.resolve(recipe=recipe,background_context='complex')['strategy_id'],'semantic_removal')
        self.assertEqual(recipe,old)
        registry=json.loads((Path(__file__).parent/'config/workflow_registry.json').read_text())
        recipes=json.loads((Path(__file__).parent/'config/generation_recipes.json').read_text())['recipes']
        for recipe in recipes.values():
            cap=strategy.capabilities(recipe,registry[recipe['workflow_id']])
            self.assertFalse(cap['native_alpha_supported']); self.assertEqual(cap['output_channels'],'RGB')

    def test_capability_metadata_does_not_change_any_registered_payload(self):
        import comfy_executor as comfy
        registry=json.loads(comfy.WORKFLOW_REGISTRY_PATH.read_text())
        baseline=copy.deepcopy(registry)
        for entry in baseline.values():entry.pop('background_capabilities',None)
        old=self.root/'old_registry.json';old.write_text(json.dumps(baseline),encoding='utf-8')
        for workflow_id in registry:
            current=comfy.build_workflow_payload(workflow_id,{},strict=True)
            with patch.object(comfy,'WORKFLOW_REGISTRY_PATH',old):
                previous=comfy.build_workflow_payload(workflow_id,{},strict=True)
            self.assertEqual(current,previous)


class FinalizationPlanningTests(unittest.TestCase):
    def setUp(self):
        self.fixture=existing_finalization.FinalizationTests(methodName='runTest')
        self.fixture.setUp(); self.addCleanup(self.fixture.doCleanups)

    def test_readonly_proposal_preserves_legacy_plan_and_session(self):
        f=self.fixture; legacy=f.plan(); before=f.load(); source=f.source.read_bytes()
        proposal=finalizer.plan_background_strategy(f.session_id,f.candidate_id,recipe_id='sdxl_game_icon_v1',
                   desired_background='transparent',background_context='controlled_solid')
        self.assertEqual(proposal['strategy_id'],'controlled_solid')
        self.assertTrue(proposal['planning_only']); self.assertEqual(before,f.load())
        self.assertEqual(source,f.source.read_bytes()); self.assertEqual(legacy['plan']['background_removal']['method'],'BiRefNet')
        self.assertEqual(f.plan()['run_id'],legacy['run_id']); f.queue.assert_not_called()

    def test_gate_still_rejects_invalid_source_validation(self):
        f=self.fixture; report=copy.deepcopy(f.report); report['status']='REVIEW'
        import production_session as sessions
        sessions.atomic_write_json(f.report_path,report)
        with self.assertRaises(ValueError):
            finalizer.plan_background_strategy(f.session_id,f.candidate_id,desired_background='transparent')
        f.queue.assert_not_called()

    def test_recipe_override_cannot_rewrite_candidate_provenance(self):
        import production_session as sessions
        f=self.fixture;state=f.load()
        sessions.get_candidate(state,f.candidate_id)['settings']['recipe_id']='sdxl_game_icon_v1'
        sessions.save_session(state)
        with self.assertRaises(ValueError):
            finalizer.plan_background_strategy(f.session_id,f.candidate_id,recipe_id='qwen_masked_edit_v1',
                                              desired_background='transparent')
        f.queue.assert_not_called()


if __name__=='__main__': unittest.main()
