// Lets the page talk to the engine like to any other UCI worker: one line per message.
var queue = [];
Module.print = Module.printErr = (line) => postMessage(line);
Module.onRuntimeInitialized = () => {
  const run = (line) => Module.ccall('command', null, ['string'], [line]);
  onmessage = (e) => run(String(e.data));
  queue.forEach(run);
};
if (typeof importScripts === 'function') onmessage = (e) => queue.push(String(e.data));
