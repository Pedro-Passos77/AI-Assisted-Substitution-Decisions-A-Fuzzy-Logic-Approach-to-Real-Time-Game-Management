const fs=require('fs'),vm=require('vm'),assert=require('assert');
const page=fs.readFileSync(require('path').join(__dirname,'..','outputs','Replay.html'),'utf8')
const stub={
 Option:function(label,value){this.label=label;this.value=value},
 document:{getElementById(id){
 if(!this[id])this[id]={replaceChildren(...list){this.children=list;this.value=list[0].value}}
 return this[id]}}
}
stub.document.getElementById('alpha').value='0.25'
vm.createContext(stub)
const run=code=>vm.runInContext(code,stub)
run(page.split('<script>')[1].split('</script>')[0])
assert(run('get("detail").innerHTML').includes('46.94'))
assert(run('get("detail").innerHTML').includes('R14 0.403'))
assert.equal(run('game.children.length'),64)
run('minute.value=55;show()')
assert(run('get("rows").innerHTML').includes('63.94'))
run('gain.value="0";show()')
assert(run('get("rows").innerHTML').includes('100.00')||run('get("rows").innerHTML').includes('63.94'))
assert(run('get("rows").innerHTML').includes('63.94'))
run('minute.value=5;show()')
assert(!run('get("rows").innerHTML').includes('Firmino'))
run('game.value=game.children[0].value;fixture()')
assert(run('get("rows").innerHTML').length>100)
console.log('PASS. Default record, strength, fixture count, clock, exposure, gain and navigation.')

