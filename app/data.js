// Review state and export helpers. No bundled sample predictions or metrics.
export const EMPTY_REVIEW = () => ({decisions:{},notes:'',complete:false,updatedAt:null});
const valid = d=>['flagged','dismissed','uncertain'].includes(d);
export function reviewedCount(review,analysis){return analysis.regions.filter(r=>valid(review.decisions[r.patch_id])).length;}
export function canComplete(analysis,review){return analysis.regions.length>0 && analysis.regions.every(r=>valid(review.decisions[r.patch_id]));}
export function setDecision(review,regionId,decision,analysis){
 if(!analysis.regions.some(r=>r.patch_id===regionId)||!valid(decision))throw new Error('Invalid review decision');
 return {...review,decisions:{...review.decisions,[regionId]:decision},complete:false,updatedAt:new Date().toISOString()};
}
export function regionBounds(region,dimensions){
 const [width,height]=dimensions,span=region.patch_size*region.downsample;
 if(!(width>0&&height>0&&span>0&&region.x>=0&&region.y>=0&&region.x+span<=width+1&&region.y+span<=height+1))throw new Error('Invalid native patch geometry');
 return {x:100*region.x/width,y:100*region.y/height,w:100*span/width,h:100*span/height};
}
export function exportReview(analysis,review){
 const {regions,id,...provenance}=analysis;
 return {schema_version:2,project:'MetaSpot',research_only:true,model_connected:true,
  disclaimer:'Internal CAMELYON16 research review, not a clinical diagnosis. Softmax scores are not calibrated probabilities. Raster components are not clinically adjudicated deposits.',
  exported_at:new Date().toISOString(),analysis:{...provenance,run_id:id},
  review_complete:canComplete(analysis,review)&&review.complete,reviewer_notes:review.notes,
  regions:regions.map(r=>({...r,coordinate_system:'level-0 pixels; patch_size at native downsample',score_type:'uncalibrated softmax',review_decision:review.decisions[r.patch_id]||'unreviewed'}))};
}

export const splitLabel=s=>({all:'All slides',train:'Training',val:'Validation',test:'Held-out test',legacy_test:'Legacy test'}[s]||s);
export function filterSlides(cases,split,query=''){const q=query.trim().toLowerCase();return cases.filter(c=>(split==='all'||c.split===split)&&`${c.id} ${c.name}`.toLowerCase().includes(q));}
