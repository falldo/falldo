"""Native Windows controls around the embedded 3D viewport."""


def install_toolbar(app):
    import System.Windows.Forms as forms
    from System.Drawing import Size

    window = app.window.native

    def row():
        panel = forms.FlowLayoutPanel()
        panel.Dock = forms.DockStyle.Top
        panel.WrapContents = False
        panel.Height = 39
        panel.Padding = forms.Padding(8, 4, 0, 0)
        return panel

    def label(text):
        item = forms.Label()
        item.Text = text
        item.AutoSize = True
        item.Margin = forms.Padding(8, 7, 5, 0)
        return item

    toolbar = row()

    def button(text, action):
        item = forms.Button()
        item.Text = text
        item.AccessibleName = text
        item.AutoSize = True
        item.Padding = forms.Padding(5, 1, 5, 1)
        item.Click += lambda sender, event: action()
        toolbar.Controls.Add(item)
        return item

    def show_error(error):
        if error:
            forms.MessageBox.Show(window, error, 'PlayMyRoom', forms.MessageBoxButtons.OK,
                                  forms.MessageBoxIcon.Warning)

    connect = button('휴대폰 연결', app.enable_receiver)
    button('촬영 미리보기', lambda: app.show('capture'))
    result = button('DA3 복셀 보기', lambda: app.show('result'))
    generate = button('3D 생성', lambda: show_error(app.restore_current()))
    button('스캔·결과 열기', lambda: show_error(app.pick('scan')))
    button('DA3 모델 폴더', lambda: show_error(app.pick('project')))

    pairing = row()
    pairing.AccessibleName = '휴대폰 연결 정보'

    def field(name, width):
        pairing.Controls.Add(label(name))
        item = forms.TextBox()
        item.AccessibleName = name
        item.ReadOnly = True
        item.Size = Size(width, 26)
        pairing.Controls.Add(item)
        return item

    address = field('PC 주소', 176)
    code = field('연결 코드', 132)
    pairing.Controls.Add(label('휴대폰 앱의 PC 연결에 입력'))

    status = label('')
    status.Dock = forms.DockStyle.Bottom
    status.AutoSize = False
    status.Height = 26
    status.Padding = forms.Padding(8, 3, 0, 0)
    status.BorderStyle = forms.BorderStyle.FixedSingle

    for control in (pairing, toolbar, status):
        window.Controls.Add(control)
        control.SendToBack()

    def refresh():
        state = app.state()
        connection = state['connection']
        pairing.Visible = app.receiver_requested.is_set()
        connect.Enabled = not app.receiver_requested.is_set()
        address.Text = connection['url'] if connection else ''
        code.Text = connection['token'] if connection else ''
        result.Enabled = state['ready']
        generate.Enabled = state['can_restore']
        frames = state['frames']
        if state['busy']:
            status.Text = state['message']
        elif state['active']:
            status.Text = f'스캔 중  |  {frames}장 수신'
        elif state['session']:
            status.Text = state['message'] or f'스캔 종료  |  {frames}장 저장됨'
        elif connection:
            status.Text = '휴대폰에서 무선 스캔을 시작하세요.'
        else:
            status.Text = state['message'] or state['network']

    timer = forms.Timer()
    timer.Interval = 350
    timer.Tick += lambda sender, event: refresh()
    window.FormClosed += lambda sender, event: timer.Dispose()
    refresh()
    timer.Start()
