(() => {
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
    document.querySelectorAll('[data-talk-animation]').forEach(figure => {
        const replay = figure.querySelector('[data-talk-replay]');
        if (!replay) return;
        const play = () => {
            figure.classList.remove('play-cycle');
            if (motion.matches) return;
            void figure.getBoundingClientRect();
            figure.classList.add('play-cycle');
        };
        const syncMotion = () => {
            replay.hidden = motion.matches;
            if (motion.matches) figure.classList.remove('play-cycle');
        };
        syncMotion();
        motion.addEventListener?.('change', syncMotion);
        replay.addEventListener('click', play);
        if ('IntersectionObserver' in window) {
            const observer = new IntersectionObserver(entries => {
                if (entries.some(entry => entry.isIntersecting)) {
                    observer.disconnect();
                    play();
                }
            }, { threshold: 0.3 });
            observer.observe(figure);
        } else {
            play();
        }
    });
})();
