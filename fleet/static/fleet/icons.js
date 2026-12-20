const glyphs = {
  bell:'M5 10a7 7 0 0 1 14 0c0 4 1.5 5 2 7H3c.5-2 2-3 2-7M10 20a2.2 2.2 0 0 0 4 0',
  close:'M6 6l12 12M6 18 18 6',
  gauge:'M3 18a10 10 0 1 1 18 0H3ZM12 15l5-6M5 13h1m1-5 1 1m4-3v1m6 6h1',
  graphics:'M3 5h18v13H3z M7 18v2h8v-2M6 8h2m-2 3h2m-2 3h2M18 11.5a3.5 3.5 0 1 1-7 0 3.5 3.5 0 0 1 7 0Z',
  system:'M4 4h16q1 0 1 1v14q0 1-1 1H4q-1 0-1-1V5q0-1 1-1ZM3 9h18M6 6.5h.1m3 0h.1M7 13l2 2-2 2m5 0h4',
  info:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM12 11v5m0-9v.3',
  laptop:'M5 5h14v11H5z M3 16h18l1 3H2z',
  server:'M4 3h16a1 1 0 0 1 1 1v6H3V4a1 1 0 0 1 1-1ZM3 14h18v6a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1ZM7 6.5h.01 M7 17.5h.01 M11 6.5h6 M11 17.5h6',
  mini:'M6 5h12q3 0 3 3v8q0 3-3 3H6q-3 0-3-3V8q0-3 3-3Z M3 13h18 M16 16h1',
  home:'M3 10 12 3l9 7v10H3Z M12 20v-7m0 3 4-3m-4 2-4-3',
  screen:'M4 4h16q1 0 1 1v10q0 1-1 1H4q-1 0-1-1V5q0-1 1-1Z M12 16v4 M8 20h8 M3 13h18',
  keyboard:'M3 5h18q1 0 1 1v12q0 1-1 1H3q-1 0-1-1V6q0-1 1-1Z M6 9h.1m3.9 0h.1m3.9 0h.1m3.9 0h.1M6 12h.1m3.9 0h.1m3.9 0h.1m3.9 0h.1M8 15.5h8',
  cloud:'M6 18a4.6 4.6 0 0 1-.5-9.1 6.8 6.8 0 0 1 13 .3A4.5 4.5 0 0 1 18 18Z',
  pulse:'M2 12h5l3-8 4 16 3-8h5',
  calendar:'M5 5h14q2 0 2 2v12q0 2-2 2H5q-2 0-2-2V7q0-2 2-2ZM3 10h18M8 3v4M16 3v4M7 14h2m3 0h1m3 0h1M7 17h2m3 0h1',
  next:'m9 6 6 6-6 6',back:'M20 12H4m7-7-7 7 7 7',down:'M12 4v16m-6-6 6 6 6-6',out:'M12 20V4m-6 6 6-6 6 6',
  cpu:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3M19 9h3m-3 6h3',
  mem:'M2 6h20v10h-2v3h-6v-3h-4v3H4v-3H2ZM6 10v2m4-2v2m4-2v2m4-2v2',
  disk:'M6 4h12l4 9v6H2v-6ZM2 13h20M6 16h.01m3 0h.01',
  net:'M7 4v16M3 8l4-4 4 4m6 12V4m-4 12 4 4 4-4',
  clock:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM12 7v5l3 2',
  active:'M5 3l15 10-7 1-3 7z',
  flask:'M8 3h8M10 3v7L4 19q-1 2 1 2h14q2 0 1-2l-6-9V3M7 15h10',
  sun:'M12 3V1m0 22v-2M3 12H1m22 0h-2M5.6 5.6 4 4m16 16-1.6-1.6M5.6 18.4 4 20M20 4l-1.6 1.6M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0Z',
  moon:'M21 13A9 9 0 1 1 11 3a7.2 7.2 0 0 0 10 10Z',
  check:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM8 12l3 3 5-6',
  warning:'M11 4Q12 2 13 4l9 15q.5 2-1.5 2h-17Q1.5 21 2 19ZM12 9v4m0 4v.2'
};
export const icon = (key,more='') => '<svg aria-hidden="true" class="af-icon '+more+'" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round"><path d="'+glyphs[key]+'"/></svg>';
export const logo='<svg class="af-logo" aria-hidden="true" viewBox="0 0 40 40"><circle cx="11" cy="11" r="5.3" fill="var(--af-gold)"/><path d="M4 29 23 2 21.3 24.6Q13 24.4 4 29" fill="var(--af-inverse)"/><path d="M26 8 27 25 38 29Z" fill="var(--af-foam)"/><path d="M1 32C16 24 23 34 39 32 29 44 19 32 1 32Z" fill="var(--af-inverse)"/></svg>';
export const wave=(()=>{
  let lines='';
  for(let j=0;j<32;j++){
    const t=j/31;
    const y=Math.round(102-46*t);
    const line='M170 '+(206-j*2)+' C360 '+(188-j*5.3)+' 450 '+(26+j*7)+' 610 '+(y+Math.round(33*Math.sin(t*4.08)))+' S850 '+(35-j*1.3)+' 1050 '+(89+j*2.8);
    lines+='<path d="'+line+'" stroke="url(#fleet-flow)" stroke-width="'+(j===0?1.35:.8)+'" opacity="'+(.75-t*.48)+'"/>';
  }
  return '<svg aria-hidden="true" class="af-wave" viewBox="0 0 1024 180" preserveAspectRatio="none" fill="none"><defs><linearGradient id="fleet-flow"><stop stop-color="var(--af-foam)" stop-opacity="0"/><stop offset=".19" stop-color="var(--af-foam)" stop-opacity=".2"/><stop offset=".47" stop-color="var(--af-foam)"/><stop offset=".72" stop-color="var(--af-sky)"/><stop offset="1" stop-color="var(--af-foam)" stop-opacity=".35"/></linearGradient></defs>'+lines+'</svg>';
})();
export const svgDefs='<svg aria-hidden="true" style="position:absolute;width:0;height:0"><defs>'+
  '<linearGradient id="fl-steel" x2=".2" y2="1"><stop stop-color="#f9fcff"/><stop offset="1" stop-color="#c0cbd8"/></linearGradient>'+
  '<linearGradient id="fl-ink" x2="0" y2="1"><stop stop-color="#596c83"/><stop offset="1" stop-color="#1a2943"/></linearGradient>'+
  '<linearGradient id="fl-metal"><stop stop-color="#657585"/><stop offset=".18" stop-color="#b7c5d5"/><stop offset=".8" stop-color="#cbd4de"/><stop offset="1" stop-color="#677688"/></linearGradient>'+
  '<linearGradient id="fl-screen" x1="0" y1="1" x2=".9" y2="0"><stop stop-color="#0c2f6f"/><stop offset=".5" stop-color="#186ffe"/><stop offset="1" stop-color="#62e6ff"/></linearGradient>'+
  '<linearGradient id="fl-mist" x1=".2" y1="1" x2="1" y2="0"><stop stop-color="#3867e9"/><stop offset=".63" stop-color="#6f5bee"/><stop offset="1" stop-color="#bfb5ff"/></linearGradient>'+
  '</defs></svg>';
export const hardware={
  laptop:'<rect x="6" y="8" width="36" height="26" rx="3" fill="#121d31" stroke="#8997a9"/><rect x="8" y="10" width="32" height="22" rx="1.2" fill="url(#fl-screen)"/><path fill="#0a267b" d="M8 32q17-5 25-22h7v22Z"/><path d="M19 32Q32 28 40 13v19Z" fill="#44abff"/><path d="M22 32q11 0 18-13v13Z" fill="#4d5ee7"/><path d="M7 34h34l5 2.5v1H2v-1Z" fill="url(#fl-steel)"/><path d="M2 37h44q-1 2-5 2H7q-4 0-5-2Z" fill="url(#fl-metal)"/><path d="M19 34h10l-.8 1.3h-8Z" fill="#72869a"/>',
  mini:'<rect x="7" y="32" width="34" height="6" rx="3" fill="url(#fl-ink)"/><rect x="3" y="17" width="42" height="19" rx="5" fill="url(#fl-metal)" stroke="#8e9fb4" stroke-width=".7"/><path d="M9 11Q10 9.5 14 9.5H34Q38 9.5 39 11L45 22Q46 26 40 26H8Q2 26 3 22Z" fill="url(#fl-steel)" stroke="#93a3b5" stroke-width=".65"/><ellipse cx="24" cy="18" rx="4" ry="2.3" fill="#8697ac"/><rect x="9" y="29" width="5" height="2" rx="1" fill="#384958"/><rect x="16" y="29" width="5" height="2" rx="1" fill="#384958"/><circle cx="35" cy="30" r="1.1" fill="#fff"/>',
  server:'<g transform="rotate(-8 24 24)"><rect x="4" y="10" width="39" height="29" rx="4" fill="#185154"/><rect x="4" y="7" width="39" height="29" rx="4" fill="#21916b"/><path d="M8 10h24v4H8Z" fill="#153147"/>'+Array.from({length:10},(_,j)=>'<path stroke="#ffd075" stroke-width="1.25" d="M'+(10+j*2.2)+' 10v3"/>').join('')+'<rect x="13" y="17" width="14" height="13" rx="1.7" fill="#26374a"/><rect x="15" y="19" width="10" height="9" rx=".6" fill="url(#fl-ink)"/><path fill="url(#fl-steel)" d="M34 10h10v7H34zM34 18h10v7H34zM33 26h11v8H33zM8 32h7v5H8zM18 33h5v4h-5zM25 33h5v4h-5z"/><path stroke="#64748b" stroke-width="2" d="M43 12v4m0 4v4m0 4v5"/><circle cx="8" cy="29" r="1.7" fill="#fec547"/><path d="M7 18h4v5H7zm22-2h2v7h-2z" fill="#294658"/></g>',
  screen:'<path d="M20 31h8l2 7h5v2H13v-2h5Z" fill="url(#fl-metal)"/><rect x="3" y="7" width="42" height="27" rx="3.5" fill="#1b2a44" stroke="#8498b2" stroke-width=".8"/><rect x="5.5" y="9.5" width="37" height="22" rx="1.4" fill="url(#fl-mist)"/><path d="M6 23Q12 13 26 23T42 16v15H6Z" fill="#95ccff"/><path d="M6 29Q16 29 23 22T42 15v16H6Z" fill="#1974ea"/><path d="M15 31Q27 30 42 21v10Z" fill="#103591"/>',
  home:'<path d="M4 21 22 5q2-2 4 0l18 16v16q0 4-4 4H8q-4 0-4-4Z" fill="#0685c9"/><path d="M4 20 22 4q2-2 4 0l18 16v15q0 4-4 4H8q-4 0-4-4Z" fill="#14aeea"/><path d="M24 39V15m0 17L13 22m11 6 10-9" fill="none" stroke="#f6fdff" stroke-width="3.1"/><g fill="#f6fdff"><circle cx="24" cy="15" r="3.4"/><circle cx="13" cy="22" r="3.4"/><circle cx="34" cy="19" r="3.4"/></g>',
  keyboard:'<rect x="2" y="25" width="44" height="11" rx="3.4" fill="#d44360"/><path d="M6 12q.5-2 3-2h30q2.5 0 3 2l4 18q0 2-2 2H4q-2 0-2-2Z" fill="url(#fl-steel)" stroke="#9aabc1" stroke-width=".7"/>'+Array.from({length:4},(_,r)=>Array.from({length:8},(_,c)=>'<rect x="'+(8-r*.7+c*(4.1+r*.2))+'" y="'+(13+r*3.78)+'" rx=".6" width="'+(3+r*.2)+'" height="2.7" fill="'+(r===0&&c===0?'#dd2951':'#71829b')+'"/>').join('')).join('')+'<rect x="14" y="28" width="20" height="2" rx=".8" fill="#677992"/>',
  cloud:'<path d="m6 13 7-7h22l7 7v8H6Z" fill="url(#fl-mist)"/>'+[0,10,20].map(y=>'<g transform="translate(0 '+y+')"><rect x="5" y="12" rx="2.5" width="38" height="9" fill="url(#fl-ink)" stroke="#94a7c4" stroke-width=".6"/><rect x="9" y="15" width="14" height="3" rx="1" fill="#162344"/><circle cx="33" cy="16.5" r="1.55" fill="#8f8fff"/><circle cx="38" cy="16.5" r="1.55" fill="#57e4ff"/></g>').join('')
};
