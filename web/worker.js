// Lets the page talk to the engine like to any other UCI worker: one line per message.
// A message { book: ArrayBuffer } hands over the opening book.
var queue = [];
Module.print = Module.printErr = (line) => postMessage(line);
Module.onRuntimeInitialized = () => {
  const run = (data) => {
    if (data && data.book) {
      FS.writeFile('/crowply.bin', new Uint8Array(data.book));
      data = 'setoption name BookFile value /crowply.bin';
    }
    Module.ccall('command', null, ['string'], [String(data)]);
  };
  onmessage = (e) => run(e.data);
  queue.forEach(run);
};
if (typeof importScripts === 'function') onmessage = (e) => queue.push(e.data);
