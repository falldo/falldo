const $ = id => document.getElementById(id);
let revision = -1;
let captureVersion = -1;
let currentSession;
let showingResult;
let preview;

async function sync() {
  try {
    const state = await window.pywebview.api.state();
    if (state.ready && state.revision !== revision) {
      revision = state.revision;
      $('viewer').src = '/da3-room.html?load=' + revision;
    }
    const nextResult = state.ready && state.screen === 'result';
    if (nextResult !== showingResult) captureVersion = -1;
    showingResult = nextResult;
    $('viewer').hidden = !showingResult;
    $('preview').hidden = showingResult;
    if (state.session !== currentSession) {
      preview?.clear();
      currentSession = state.session;
      captureVersion = -1;
    }
    if (!showingResult && state.capture_version !== captureVersion) {
      if (state.frames) {
        if (!preview) {
          const { createPreview } = await import('./desktop-preview.js');
          preview = createPreview($('preview'));
        }
        const response = await fetch('/api/preview', {cache:'no-store'});
        if (!response.ok) throw Error('촬영 미리보기를 읽을 수 없습니다.');
        const model = await response.json();
        if (model.session_id === state.session) {
          preview.update(model);
          $('waiting').textContent = '유효한 깊이 데이터를 기다리는 중…';
          $('waiting').hidden = model.positions.length > 0;
        }
      } else {
        $('waiting').textContent = state.connection ? '휴대폰에서 무선 스캔을 시작하세요.'
          : '휴대폰 연결을 누른 뒤 휴대폰에서 무선 스캔을 시작하세요.';
        $('waiting').hidden = false;
      }
      captureVersion = state.capture_version;
    }
  } catch (error) {
    $('waiting').hidden = false;
    $('waiting').textContent = error.message;
    captureVersion = -1;
  } finally {
    setTimeout(sync, 600);
  }
}

window.addEventListener('pywebviewready', sync, {once:true});
