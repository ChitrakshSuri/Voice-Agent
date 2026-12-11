// One conversation shared by text and voice: whatever was said in chat is context for the call and the other way round.
const MAX_TURNS = 12, MAX_CHARS = 1500;
export const conv = {
  turns: [],
  add(role, content) {
    content = String(content || '').trim().slice(0, MAX_CHARS);
    if (content) this.turns.push({ role, content });
  },
  // the last turns, in the shape the server accepts (it cleans and alternates them again)
  history() { return this.turns.slice(-MAX_TURNS).map((t) => ({ ...t })); },
};
export const MODES = ['quick', 'balanced', 'deep'];
export const MODE_HINT = { quick: 'Fastest answers', balanced: 'Better reasoning', deep: 'Most thorough, limited per day' };
