import os,time,copy,unittest
from unittest.mock import patch
import numpy as np
from agentic_cap.tabletop_multiview import measure_object
from agentic_cap.tabletop_evidence import stamp_packet,source_for
from agentic_cap.tabletop_sensors import support_surface,THRESHOLDS

class CurrentEdgeSupportTests(unittest.TestCase):
    def data(self):
        now=time.time();T=np.diag([1.,-1.,-1.,1.]);T[2,3]=1.2
        depth=np.full((240,320),.4);mask=np.zeros(depth.shape,bool);mask[80:160,120:200]=True;depth[mask]=.36
        cam=dict(rgb=np.full((240,320,3),128,dtype=np.uint8),depth=depth,intrinsics=np.array([[200.,0,160],[0,200.,120],[0,0,1]]),camera_to_world=T,captured_at=now)
        packet=dict(captured_at=now,control_step=5,cameras={'overview':cam});stamp_packet(packet,'test')
        ref=dict(surface_q02_xyz=[-.075,-.075,.8],surface_q98_xyz=[.075,.075,.84],surface_span_xyz=[.14,.14,.04],surface_median_xyz=[0,0,.84],observed_height_m=.04,captured_at=now-5)
        identities={'platform':dict(chroma=[1/3]*3,identity_observed_at=now)}
        return packet,mask,ref,identities
    def measure(self,packet,mask,ref,identities):
        o=measure_object(packet,'platform',identities,reference=ref,movable=False,initial_mask=mask)
        o['evidence_source']=source_for(packet,o.get('contributing_cameras',['overview']));return o
    def partial(self):
        p,m,r,i=self.data();p['cameras']['overview']['depth'][80:160,155:200]=np.nan;return p,m,r,i
    def test_current_natural_edge_completes_inset_region(self):
        with patch.dict(os.environ,{'TABLETOP_EDGE_SUPPORT':'1'}):
            p,m,r,i=self.partial();o=self.measure(p,m,r,i);s=support_surface(o,r)
            self.assertIsNotNone(s,o.get('edge_support_diagnostics'));self.assertIn('current_top_table_edges',s['completion']['method'])
            self.assertGreater(s['surface_q02_xyz'][0],-.072);self.assertLess(s['surface_q98_xyz'][0],.072)
            self.assertEqual(s['completion']['uncertainty_m'],.01)
    def test_disabled_keeps_partial_top_unknown(self):
        p,m,r,i=self.partial()
        with patch.dict(os.environ,{'TABLETOP_EDGE_SUPPORT':'0'}):self.assertIsNone(support_surface(self.measure(p,m,r,i),r))
    def test_nan_and_zero_holes_are_not_natural_edges(self):
        with patch.dict(os.environ,{'TABLETOP_EDGE_SUPPORT':'1'}):
            for missing in [np.nan,0.]:
                p,m,r,i=self.data();d=p['cameras']['overview']['depth'];d[80:160,120:200]=missing;d[85:155,135:155]=.36
                o=self.measure(p,m,r,i);self.assertIsNone(support_surface(o,r))
    def test_segmentation_crop_without_depth_edge_is_unknown(self):
        with patch.dict(os.environ,{'TABLETOP_EDGE_SUPPORT':'1'}):
            p,m,r,i=self.data();m[:]=False;m[85:155,135:155]=True
            self.assertIsNone(support_surface(self.measure(p,m,r,i),r))
    def test_foreground_robot_occlusion_is_not_table_witness(self):
        with patch.dict(os.environ,{'TABLETOP_EDGE_SUPPORT':'1'}):
            p,m,r,i=self.data();p['cameras']['overview']['depth'][80:160,120:200]=.3
            m[:]=False;m[85:155,135:155]=True;p['cameras']['overview']['depth'][m]=.36
            self.assertIsNone(support_surface(self.measure(p,m,r,i),r))
    def test_image_frame_truncation_remains_unknown(self):
        with patch.dict(os.environ,{'TABLETOP_EDGE_SUPPORT':'1'}):
            p,m,r,i=self.data();m[:]=False;m[80:160,:35]=True;p['cameras']['overview']['depth'][m]=.36
            self.assertEqual(self.measure(p,m,r,i)['status'],'unknown')
    def test_wrong_reference_height_is_unknown(self):
        with patch.dict(os.environ,{'TABLETOP_EDGE_SUPPORT':'1'}):
            p,m,r,i=self.partial();r['observed_height_m']=.1
            self.assertIsNone(support_surface(self.measure(p,m,r,i),r))
    def test_two_missing_axes_still_unknown(self):
        with patch.dict(os.environ,{'TABLETOP_EDGE_SUPPORT':'1'}):
            p,m,r,i=self.data();p['cameras']['overview']['depth'][110:160,120:200]=np.nan;p['cameras']['overview']['depth'][80:160,150:200]=np.nan
            self.assertIsNone(support_surface(self.measure(p,m,r,i),r))
    def test_internal_table_depth_contradicts_solid_support(self):
        with patch.dict(os.environ,{'TABLETOP_EDGE_SUPPORT':'1'}):
            p,m,r,i=self.partial();p['cameras']['overview']['depth'][100:140,135:150]=.4
            self.assertIsNone(support_surface(self.measure(p,m,r,i),r))
    def test_oversized_prior_rejected_by_current_table_points(self):
        with patch.dict(os.environ,{'TABLETOP_EDGE_SUPPORT':'1'}):
            p,m,r,i=self.partial();r['surface_span_xyz'][0]=.24
            self.assertIsNone(support_surface(self.measure(p,m,r,i),r))
    def test_stale_wrong_camera_frame_or_prior_cannot_refresh_edge_proof(self):
        with patch.dict(os.environ,{'TABLETOP_EDGE_SUPPORT':'1'}):
            p,m,r,i=self.partial();original=self.measure(p,m,r,i);self.assertTrue(original['edge_support_regions'])
            for bad in ['time','camera','frame','reference','object']:
                o=copy.deepcopy(original);ref=copy.deepcopy(r);c=o['edge_support_regions'][0]
                if bad=='time':c['captured_at']-=.2
                if bad=='camera':c['camera']='other'
                if bad=='frame':c['control_step']+=1
                if bad=='reference':ref['surface_span_xyz'][0]+=.01
                if bad=='object':o['view_geometry']['overview']['surface_q02_xyz'][0]+=.1
                self.assertIsNone(support_surface(o,ref))
    def test_support_subset_cannot_certify_full_object_occupancy(self):
        with patch.dict(os.environ,{'TABLETOP_EDGE_SUPPORT':'1'}):
            p,m,r,i=self.partial();o=self.measure(p,m,r,i)
            self.assertIsNotNone(support_surface(o,r))
            self.assertIsNone(support_surface(o,r,allow_edge_region=False))
    def test_subset_outside_does_not_refute_a_true_on_relation(self):
        import test_tabletop_sensors as fixtures
        from agentic_cap.tabletop_sensors import verify
        s,h,r=fixtures.EvidenceTests().data()
        for row in [s,*h]:
            row['objects']['block_a'].update(surface_q02_xyz=[.06,-.02,.85],surface_q98_xyz=[.1,.02,.89],surface_median_xyz=[.08,0,.88])
        subset=copy.deepcopy(s['objects']['platform']);subset.update(surface_q02_xyz=[-.03,-.03,.8],surface_q98_xyz=[.03,.03,.85],completion={'method':'current_top_table_edges_and_measured_size_inset'})
        with patch('agentic_cap.tabletop_sensors.support_surface',return_value=subset):
            self.assertEqual(verify(fixtures.EvidenceTests().goal(),s,h,r)['status'],'unknown')
    def test_original_thresholds_unchanged(self):
        self.assertEqual(THRESHOLDS['window_seconds'],.6);self.assertEqual(THRESHOLDS['minimum_samples'],3);self.assertEqual(THRESHOLDS['support_gap_m'],.018)
if __name__=='__main__':unittest.main()
