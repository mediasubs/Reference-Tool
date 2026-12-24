// Run with node --test test_screening.js. No browser dependencies.
const {test} = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const src = fs.readFileSync(__dirname + "/static/index.html","utf8").split("<script>")[1].split("</script>")[0];
new vm.Script(src);
test("screening decisions, evidence, filters, and export",()=>{
  const listeners={};
  const pane={addEventListener:(name,fn)=>listeners[name]=fn};
  const papers=[{id:"P1",title:"One",ai:{columns:{Methods:{status:"verified",value:"trial",quote:"Trial with volunteers."},
    Sample:{status:"removed",value:"invented"}}}},{id:"P2",title:"Other"}];
  const turn={data:{papers}};
  let csv="", saved=0;
  const ctx=vm.createContext({state:{columns:["Methods","Sample"]},$:()=>pane,findPaper:id=>papers.find(x=>x.id===id),
    activeTurn:()=>turn,saveAll:()=>saved++,renderResults:()=>{},sorted:p=>p,download:(_,s)=>csv=s});
  vm.runInContext(src.match(/const esc = .*;/)[0]+"\n"+src.slice(src.indexOf("const decisions ="),src.indexOf("function goPage")),ctx);
  listeners.change({target:{dataset:{review:"P1"},value:"include"}});
  listeners.change({target:{dataset:{reason:"P1"},value:"=formula <script>"}});
  listeners.click({target:{dataset:{filterReview:"include"},hasAttribute:()=>false}});
  assert.equal(saved,3);
  assert.equal(ctx.visiblePapers(turn).length,1);
  assert.match(ctx.reviewFields(papers[0]),/selected>Include/);
  assert.match(ctx.reviewFields(papers[0]),/&lt;script&gt;/);
  assert.match(ctx.reviewBar(turn,ctx.visiblePapers(turn)),/1 of 2 reviewed/);
  ctx.exportEvidence(turn);
  assert.match(csv,/Trial with volunteers/);
  assert.match(csv,/'=formula/);
  assert.doesNotMatch(csv,/Other|invented/);
  turn.reviewFilter="exclude";
  assert.equal(ctx.visiblePapers(turn).length,0);
  assert.match(ctx.reviewBar(turn,[]),/data-filter-review="all"/);
});
test("comparison evidence, study counts and safe CSV",()=>{
  const ctx=vm.createContext({$:()=>({addEventListener(){}})});
  vm.runInContext(src.match(/const esc = .*;/)[0]+"\n"+src.slice(src.indexOf("const decisions ="),src.indexOf("function goPage")),ctx);
  const papers=[{id:"P1",title:"=payload",text_scope:"fulltext",ai:{columns:{"Study type":{value:"RCT",quote:"Randomized trial",status:"verified"}},stance:"yes",stance_quote:"It worked."}}];
  const entry={inputs:{question:"Effect?"},data:{total:1,counts:{answered:1,flagged:1},rows:[
    {id:"P1",scope:"full text",criteria:"flagged",hits:[{category:"flag",term:"pilot",quote:"<tag>",section:"Methods"}],
      evidence:[{quote:"The score rose.",section:"Results"}]}]}};
  assert.equal(ctx.snapshot(papers)[0][1].yes,1);
  assert.match(ctx.compareControls({data:{mode:"stance"}},papers),/RCT/);
  assert.doesNotMatch(ctx.compareControls({data:{mode:"deep"}},papers),/<th>Yes/);
  const html=ctx.compareOutput(entry,papers);
  assert.match(html,/&lt;tag&gt;/);
  assert.match(html,/📍 Section: Results/);
  const csv=ctx.comparisonCSV(entry,papers);
  assert.match(csv,/'=payload/);
  assert.match(csv,/"Results","The score rose."/);
  assert.equal(csv.split("\r\n").length,3);
});
